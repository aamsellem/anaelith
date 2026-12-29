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
let M = null, pick = "", hot = mem.get("anaelith.uncensored") === "1", want = null;      // want: { id, at } a load asked for
const rows = () => (M && M.models) || [];
const mains = () => rows().filter(m => !m.parent);
const twinOf = m => rows().find(x => x.parent === m.id && typeof x.uncensored === "boolean");
const onCard = m => m.status.value === "loaded" && m.parked_mib == null && !m.asleep;
const cur = () => mains().find(m => m.id === pick) || mains().find(onCard) || null;
const nameFor = m => { const w = twinOf(m); return !w ? m.id : w.uncensored === hot ? w.id : m.id; };
const pretty = id => id.replace(/-Uncensored$/, "").replace(/^NemoChonk-/, "NemoChonk ").replace(/^Muse-Glimmer-/, "Muse Glimmer ").replace(/^Qwen4-/, "Qwen4 ");
const loading = m => m.status.value === "loading" || !!(want && want.id === m.id && !onCard(m));

function choose(m) {
  pick = m.id;
  if (!onCard(m) && !(want && want.id === m.id)) { want = { id: m.id, at: performance.now() }; src.load(m.id); }
  paint();
}
function side(v) { hot = v; mem.set("anaelith.uncensored", v ? "1" : "0"); paint(); }

const marks = [];                                   // what happened on the ribbon's two minutes: { at, text }
function receive(s) {
  const had = !!M, before = M && mains().find(onCard); M = s;
  const now = mains().find(onCard);
  if (now && before && now.id !== before.id || now && !before && had) marks.push({ at: performance.now(), text: t("loaded", { n: pretty(now.id) }) });
  if (want && now && now.id === want.id) { const s1 = (performance.now() - want.at) / 1000; if (s1 > 9) mem.set(`anaelith.load.${want.id}`, Math.round(s1)); want = null; }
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
      } catch (_) { note(t("off")); await new Promise(r => setTimeout(r, 2000)); }
    }
  },
  load(id) { fetch("v1/load", { method: "POST", headers: head(), body: JSON.stringify({ model: id }) }).then(async r => { if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error || {}).message || r.status); }).catch(e => { want = null; note(e.message); paint(); }); },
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
/* the models on their way: the server says why each is not served yet, {name: reason}; one that is off is not shown, a censored and uncensored pair is one */
function soon() {
  return Object.entries(M && M.coming || {}).filter(([id, why]) => !rows().some(m => m.id === id) && !/-Uncensored$/.test(id) && !/^it is off/.test(why)).map(([id, why]) => {
    const p = /^downloading, (\d+) %/.exec(why);
    return { id, p: p ? +p[1] : null, is: p ? t("getP", { p: p[1] }) : /^waiting for its download/.test(why) ? t("get") : /^it joins/.test(why) ? t("soon") : why };
  });
}
function paint() {
  const c = cur(), L = M && M.live || {}, now = mains().find(onCard), pct = L.load && Number.isFinite(L.load.percent) ? L.load.percent : null;
  const pair = c && twinOf(c); document.body.classList.toggle("hot", !!pair && hot); document.body.classList.toggle("dark", !now);
  const html = mains().map(m => {
    const w = twinOf(m), ld = loading(m), on = onCard(m), ins = (m.architecture || {}).input_modalities || [], k = m.context_length ? (m.context_length >= 1e6 ? `${Math.round(m.context_length / 1048576)}M` : `${Math.round(m.context_length / 1024)}K`) : "";
    const secs = mem.get(`anaelith.load.${m.id}`), is = ld ? (pct != null ? t("loadP", { p: pct }) : t("load")) : on ? t("on") : m.parked_mib != null || m.asleep ? t("parked") : secs ? t("awayT", { s: secs }) : t("away");
    return `<article class="slab${on ? " on" : ""}${ld ? " ld" : ""}" data-m="${esc(m.id)}"><button type="button" class="go" data-go="${esc(m.id)}"${on ? ' aria-current="true"' : ""}><h2>${esc(pretty(m.id))}</h2><p class="is">${esc(is)}</p>`
      + `<p class="can">${esc([ins.includes("video") ? t("vid") : ins.includes("image") ? t("img") : "", k ? t("ctx", { n: k }) : ""].filter(Boolean).join(lang === "ar" ? "، " : lang === "zh" ? "，" : ", "))}</p></button>`
      + (w && c && c.id === m.id ? `<div class="sides" role="radiogroup" aria-label="${esc(pretty(m.id))}"><button type="button" role="radio" data-side="0" aria-checked="${!hot}">${esc(t("cen"))}</button><button type="button" role="radio" data-side="1" aria-checked="${hot}">${esc(t("unc"))}</button></div>` : "")
      + (ld ? `<div class="fill"><i style="width:${pct == null ? 12 : pct}%"></i></div>` : "") + `</article>`;
  }).join("") + soon().map(x => `<article class="slab soon"><div class="go"><h2>${esc(pretty(x.id))}</h2><p class="is">${esc(x.is)}</p></div>${x.p == null ? "" : `<div class="fill"><i style="width:${x.p}%"></i></div>`}</article>`).join("");
  if (html !== drawn) {
    const f = document.activeElement && document.activeElement.closest("#models") ? document.activeElement : null, sel = f && (f.dataset.go ? `[data-go="${CSS.escape(f.dataset.go)}"]` : `[data-side="${f.dataset.side}"]`);
    const box = $("#models"), sx = box.scrollLeft; box.innerHTML = html; drawn = html; box.scrollLeft = sx;
    if (c && c.id !== centred && box.scrollWidth > box.clientWidth) { centred = c.id; const e = box.querySelector(`[data-m="${CSS.escape(c.id)}"]`); box.scrollTo({ left: e.offsetLeft - box.offsetLeft - (box.clientWidth - e.offsetWidth) / 2, behavior: still ? "auto" : "smooth" }); }
    if (sel) { const e = $("#models " + sel); if (e) e.focus(); }
  }
  const g = M && M.hardware && (M.hardware.gpus || [])[0], ld = mains().find(loading);
  const put = (s, v) => { const e = $(s); if (e.textContent !== v) e.textContent = v; };
  put("#now", ld ? pretty(ld.id) : now ? pretty(now.id) : M ? t("none") : "");
  put("#fact", ld ? (pct != null ? t("loadP", { p: pct }) : t("load")) : now && g ? t("fact", { a: num(g.mem_used / 2 ** 30, 1), b: num(g.mem_total / 2 ** 30), t: Math.round(g.temp) }) : M ? t("pick") : "");
  put("#speednote", L.queued ? t("queue", { n: L.queued }) : L.slots && L.slots.active > 1 ? t("many", { n: L.slots.active }) : L.state === "reading" ? t("reading") : "");
  document.querySelector(".pic").classList.toggle("no", !!c && !((c.architecture || {}).input_modalities || []).includes("image"));
}
$("#models").onclick = e => { const b = e.target.closest("button"); if (!b) return; if (b.dataset.side) side(b.dataset.side === "1"); else choose(mains().find(m => m.id === b.dataset.go)); };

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
    : `<div class="hint">${esc(t("hint"))}${["try1", "try2", "try3"].map(k => `<button type="button">${esc(t(k))}</button>`).join("")}</div>`;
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
const cv = $("#scene"), g = cv.getContext("2d"); let W = 0, H = 0, R = {}, heat = hot ? 1 : 0, born = performance.now(), shown = 0, px = 0, py = 0;
const COOL = [127, 227, 230], DEEP = [58, 128, 168], EMBER = [255, 138, 60], ROSE = [206, 44, 92], GREY = [170, 200, 205];
const mix = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k), rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`, ease = k => 1 - Math.pow(1 - Math.min(1, Math.max(0, k)), 3);
function measure() {
  const d = Math.min(2, devicePixelRatio || 1); W = innerWidth; H = innerHeight; cv.width = W * d; cv.height = H * d; g.setTransform(d, 0, 0, d, 0, 0);
  R = { core: $(".core").getBoundingClientRect(), speed: $("#speed").getBoundingClientRect(), chat: $("#chat").getBoundingClientRect(), slabs: [] };
}
addEventListener("resize", measure); addEventListener("pointermove", e => { px = e.clientX / W - .5; py = e.clientY / H - .5; }, { passive: true });
const at = (p, k) => { const u = 1 - k; return [u * u * u * p[0] + 3 * u * u * k * p[2] + 3 * u * k * k * p[4] + k * k * k * p[6], u * u * u * p[1] + 3 * u * u * k * p[3] + 3 * u * k * k * p[5] + k * k * k * p[7]]; };
const comets = [];                                  // light on the fibres: { path(): curve, k: 0..1, v, c, s }
const seed = i => { const x = Math.sin(i * 127.1) * 43758.5453; return x - Math.floor(x); };
function fan(x0, y0, x1, y1, s0, s1, n, i, now) {    // fibre i of a bundle of n that leaves (x0, y0) spread over s0 and lands at (x1, y1) over s1
  const f = n > 1 ? i / (n - 1) - .5 : 0, w = Math.sin(now / 2600 + i * .55) * 5, b = (x1 - x0) * (.42 + seed(i) * .14);
  return [x0, y0 + f * s0, x0 + b, y0 + f * s0 * 1.7 + w, x1 - b, y1 + f * s1 * .8 - w, x1, y1 + f * s1];
}
function strand(p, c, a, w, grow) {
  g.beginPath(); g.moveTo(p[0], p[1]);
  if (grow >= 1) g.bezierCurveTo(p[2], p[3], p[4], p[5], p[6], p[7]); else for (let k = .04; k <= grow; k += .04) { const q = at(p, k); g.lineTo(q[0], q[1]); }
  g.strokeStyle = rgba(c, a); g.lineWidth = w; g.stroke();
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
  if (R.core.width) {
    planet(cx + px * -16, cy + py * -12, now, lit, low, !!now1, grow);
    g.globalCompositeOperation = "lighter";
    /* models to the card */
    for (const s of R.slabs) {
      const m = mains().find(x => x.id === s.id); if (!m) continue;
      const on = onCard(m), ld = loading(m), parked = !on && (m.parked_mib != null || m.asleep), n = on || ld ? 22 : parked ? 9 : 5, c = on || ld ? lit : GREY, a = on ? .27 : ld ? .2 : parked ? .13 : .07;
      const curve = i => fan(s.x, s.y, cx - 86, cy, s.h * .5, 9, n, i, now);
      for (let i = 0; i < n; i++) strand(curve(i), on && i % 3 === 0 ? low : c, a * (.45 + seed(i + 3) * .8), i % 5 ? .8 : 1.3, grow);
      if (ld && Math.random() < dt * 34) { const i = Math.random() * n | 0; comets.push({ p: () => fan(s.x, s.y, cx - 86, cy, s.h * .5, 9, n, i, last), k: 0, v: .75 + Math.random() * .5, s: 2.1 }); }
      else if (on && !busy && Math.random() < dt * .8) { const i = Math.random() * n | 0; comets.push({ p: () => fan(s.x, s.y, cx - 86, cy, s.h * .5, 9, n, i, last), k: 0, v: .28, s: 1.3 }); }
    }
    /* the card to the conversation */
    const y1 = R.chat.top + R.chat.height * .46, sp = R.chat.height * .78, nf = 26, out = i => fan(cx + 86, cy, R.chat.left, y1, 9, sp, nf, i, last);
    for (let i = 0; i < nf; i++) strand(out(i), i % 4 ? lit : low, (now1 ? busy ? .24 : .1 : .04) * (.4 + seed(i + 40)), i % 6 ? .8 : 1.3, grow);
    let due = Math.min(3, pulse); pulse = 0; if (busy && !due && Math.random() < dt * 14) due = 1;
    for (; due > 0 && comets.length < 220; due--) { const i = Math.random() * nf | 0; comets.push({ p: () => out(i), k: 0, v: .9 + Math.random() * .6, w: Math.random() < .4, s: 2 }); }
    for (let q = comets.length - 1; q >= 0; q--) {
      const o = comets[q]; o.k += dt * o.v; if (o.k >= 1) { comets.splice(q, 1); continue; }
      const p = o.p(), c = o.w ? [255, 246, 232] : lit; g.lineCap = "round";
      for (let j = 0; j < 7; j++) { const a = at(p, Math.max(0, o.k - j * .013)), b = at(p, Math.max(0, o.k - (j + 1) * .013)); g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.strokeStyle = rgba(c, .75 * (1 - j / 7)); g.lineWidth = o.s * (1 - j / 9); g.stroke(); }
      const h = at(p, o.k), gl = g.createRadialGradient(h[0], h[1], 0, h[0], h[1], o.s * 5); gl.addColorStop(0, rgba(c, .6)); gl.addColorStop(1, rgba(c, 0)); g.fillStyle = gl; g.beginPath(); g.arc(h[0], h[1], o.s * 5, 0, 7); g.fill();
    }
    ring(cx, cy, now, lit); ribbon(now, dt, lit, low, grow);
    g.globalCompositeOperation = "source-over";
  }
}
/* the planet's ground: a map of 1024 x 512, tileable along its first side, made once. LAND is relief in a low light with grain in it, VEIN the
   thin lines of light that run over it and a few bright points. */
const GW = 1024, GH = 512; let LAND = null, VEIN = null, globe = null;
function ground() {
  LAND = new Float32Array(GW * GH); VEIN = new Float32Array(GW * GH); const high = new Float32Array(GW * GH);
  const rnd = (x, y, k) => { let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(k, 974711) | 0; h = Math.imul(h ^ h >>> 13, 1274126177); return ((h ^ h >>> 16) >>> 0) / 4294967296; };
  const noise = (x, y, per, k) => { const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v), i0 = ((i % per) + per) % per, i1 = (i0 + 1) % per; const p = rnd(i0, j, k), q = rnd(i1, j, k), c = rnd(i0, j + 1, k), d = rnd(i1, j + 1, k); return p + (q - p) * a + (c - p) * b + (p - q - c + d) * a * b; };
  for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) {
    let h = 0, amp = .5, f = 8; for (let o = 0; o < 5; o++) { h += amp * noise(x / GW * f, y / GW * f, f, o); amp *= .52; f *= 2; }
    high[y * GW + x] = h; const w = noise(x / GW * 6 + h * 1.6, y / GW * 6 + h, 6, 9), line = 1 - Math.abs(2 * w - 1);
    VEIN[y * GW + x] = Math.pow(line, 26) * (.35 + .65 * noise(x / GW * 32, y / GW * 32, 32, 11)) + (rnd(x, y, 21) > .9982 ? .9 * rnd(x, y, 22) : 0);
  }
  for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) {
    const i = y * GW + x, lee = high[Math.min(GH - 1, y + 2) * GW + (x + 3) % GW]; LAND[i] = Math.max(0, .12 + (high[i] - .42) * 1.25 + (high[i] - lee) * 7) * (.8 + .4 * rnd(x, y, 5));
  }
}
function surface(cx, y, r, now, lit, low, a) {       // the ground under the glow: it rolls slowly from the horizon towards the reader
  const w = Math.ceil(r * 2), h = Math.ceil(r * .92); if (!LAND) ground();
  if (!globe || globe.w !== w) {
    const c = document.createElement("canvas"); c.width = w; c.height = h; const x = c.getContext("2d"), n = w * h, G = globe = { c, x, w, at: -1e9, img: x.createImageData(w, h), lon: new Float32Array(n), row: new Int32Array(n), sun: new Float32Array(n) }, ca = Math.cos(.32), sa = Math.sin(.32);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const nx = (i + .5 - r) / r, ny = (j + .5 - r) / r, q = 1 - nx * nx - ny * ny, k = j * w + i; if (q <= 0) { G.row[k] = -1; continue; }
      const nz = Math.sqrt(q), ax = nx * ca + ny * sa, ay = ny * ca - nx * sa; G.lon[k] = Math.atan2(ay, nz) * GW / 2.1; G.row[k] = Math.min(GH - 1, (Math.asin(ax) / Math.PI + .5) * GH | 0) * GW;
      G.sun[k] = Math.min(1, nz * 9) * Math.pow(Math.max(0, -.28 * nx - .86 * ny + .12 * nz), 1.5) * 1.25;       // light from above, a soft edge at the horizon
    }
  }
  const G = globe; if (now - G.at > 45) {
    G.at = now; const d = G.img.data, turn = still ? 0 : now / 1000 * 5.5, hot = mix(lit, [255, 255, 255], .35), base = mix(low, lit, .28);
    for (let k = 0, o = 0; k < G.row.length; k++, o += 4) {
      const row = G.row[k]; if (row < 0) continue;
      const i = row + (G.lon[k] - turn & GW - 1), l = LAND[i] * G.sun[k], v = VEIN[i] * G.sun[k], t = l + v + .0001;
      d[o] = (base[0] * l + hot[0] * v) / t; d[o + 1] = (base[1] * l + hot[1] * v) / t; d[o + 2] = (base[2] * l + hot[2] * v) / t; d[o + 3] = Math.min(255, (l * .95 + v * .8) * 255);
    }
    G.x.putImageData(G.img, 0, 0);
  }
  g.globalAlpha = Math.min(1, a * 1.9); g.drawImage(G.c, cx - r, y - r); g.globalAlpha = 1;
}
function planet(cx, cy, now, lit, low, on, grow) {   // the glow of a horizon behind the card
  const r = Math.min(R.speed.top - 40, (R.chat.left - 340)) * .62, y = cy + r * .62, a = (on ? .5 : .22) * grow * (.95 + .05 * Math.sin(now / 1900));
  const rim = g.createRadialGradient(cx, y, r * .72, cx, y, r * 1.22); rim.addColorStop(0, "rgba(0,0,0,0)"); rim.addColorStop(.46, rgba(low, a * .5)); rim.addColorStop(.55, rgba(mix(lit, [235, 248, 250], .4), a * .95)); rim.addColorStop(.585, rgba(lit, a * .5)); rim.addColorStop(.72, rgba(low, a * .2)); rim.addColorStop(1, "rgba(0,0,0,0)");
  g.save(); g.beginPath(); g.rect(0, 0, W, H); g.clip(); g.globalCompositeOperation = "source-over"; surface(cx, y, r * .985, now, lit, low, a); g.fillStyle = rim; g.beginPath(); g.arc(cx, y, r * 1.24, Math.PI * 1.04, Math.PI * 1.96); g.arc(cx, y, r * .6, Math.PI * 1.96, Math.PI * 1.04, true); g.fill();
  const cut = g.createLinearGradient(cx - r * 1.25, 0, cx + r * 1.25, 0); cut.addColorStop(0, "rgba(0,0,0,1)"); cut.addColorStop(.28, "rgba(0,0,0,.25)"); cut.addColorStop(.42, "rgba(0,0,0,0)"); cut.addColorStop(.62, "rgba(0,0,0,0)"); cut.addColorStop(.8, "rgba(0,0,0,.45)"); cut.addColorStop(1, "rgba(0,0,0,1)");
  g.globalCompositeOperation = "destination-out"; g.fillStyle = cut; g.fillRect(cx - r * 1.26, y - r * 1.26, r * 2.52, r * 1.5);
  const fall = g.createLinearGradient(0, y - r * .7, 0, y - r * .1); fall.addColorStop(0, "rgba(0,0,0,0)"); fall.addColorStop(1, "rgba(0,0,0,1)"); g.fillStyle = fall; g.fillRect(cx - r * 1.26, y - r * .7, r * 2.52, r); g.restore();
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
function measureSlabs() { R.slabs = [...document.querySelectorAll(".slab")].map(e => { const b = e.getBoundingClientRect(); return { id: e.dataset.m, x: b.right, y: b.top + b.height / 2, h: b.height }; }); const c = $(".core").getBoundingClientRect(); if (c.top !== R.core.top || c.left !== R.core.left) measure(); }
addEventListener("load", measure); measure(); requestAnimationFrame(frame); src.start();
})();
