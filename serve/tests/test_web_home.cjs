"use strict";
/* The home page: its words (the same keys and fields in every language, every key used exists), and the page run on a small DOM: the models it lists,
   the ones on their way, a click that loads one, the uncensored switch, the key form and what a question sends. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");
const js = web("home.js"), html = web("home.html");

// the words
const words = (() => { const w = {}; vm.runInNewContext(web("home-i18n.js"), { window: w }); return w.HOME_WORDS; })();
const console_ = [...web("index.html").matchAll(/^ {2}(\w\w): \{ name/gm)].map(m => m[1]).sort();
assert.deepEqual(Object.keys(words).sort(), console_, "the home page speaks the console's languages");
const fields = s => (s.match(/\{\w\}/g) || []).sort().join();
for (const [l, w] of Object.entries(words)) {
  assert.deepEqual(Object.keys(w).sort(), Object.keys(words.en).sort(), l);
  for (const k of Object.keys(w)) { assert.ok(w[k], `${l}.${k}`); assert.equal(fields(w[k]), fields(words.en[k]), `${l}.${k}`); }
}
const used = new Set([...js.matchAll(/\bt\("(\w+)"/g), ...html.matchAll(/data-t="(\w+)"/g)].map(m => m[1]).concat("o_light", "o_fast", "o_large", "o_duo", ...["absent", "found", "away", "taken", "forgotten", "old", "clock", "refused", "rest", "need"].map(k => `s_${k}`), "f_card", "f_mem", "f_disk", "f_ms", "turn", "vid", "img", "take", "goOn", "send", "stop", "try1", "try2", "try3", "name", "no_half", "no_family", "no_big", "applying", "off", ...["fast", "usual", "long"].flatMap(k => [`kit_${k}`, `kit_${k}_is`]), ...["none", "low", "medium", "high", "xhigh", "max"].map(e => `e_${e}`), "kvFine", "kvEven", "kvTight", "setKv", "setEffort", "setTemp", "setSlots", "setCache", "setNote", "liveNote", "setKeep", "setApply", "ssd", "next", "learnt", ...["context", "effort", "temperature", "kv", "slots", "cache_mib", "pictures"].flatMap(k => ["", "_is", "_less", "_more"].map(x => `l_${k}${x}`))));
assert.deepEqual([...used].sort(), Object.keys(words.en).sort(), "every word is used, every word used exists");

// the page
function boot({ store = {}, answers = [], language = "en-US" } = {}) {
  const els = {}, calls = [], session = {};
  const cls = () => { const s = new Set(); return { add: c => s.add(c), remove: c => s.delete(c), toggle: (c, on) => on ? s.add(c) : s.delete(c), contains: c => s.has(c) }; };
  const el = id => ({ id, innerHTML: "", textContent: "", value: "", style: {}, dataset: {}, classList: cls(), attrs: {}, children: [], scrollHeight: 0, scrollTop: 0, clientHeight: 0, scrollWidth: 0, clientWidth: 0,
    setAttribute(k, v) { this.attrs[k] = v; }, focus() {}, append(...x) { this.children.push(...x); }, querySelector: () => null, insertAdjacentHTML(_w, h) { this.innerHTML += h; },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 0, height: 0 }), getContext: () => ({ setTransform() {} }), requestSubmit() { return this.onsubmit({ preventDefault() {} }); } });
  const $ = s => els[s] || (els[s] = el(s));
  const kv = o => ({ getItem: k => k in o ? o[k] : null, setItem: (k, v) => { o[k] = String(v); } });
  let push;
  const stream = () => ({ ok: true, status: 200, body: { getReader: () => ({ read: () => new Promise(r => { push = s => r({ done: false, value: Buffer.from(`event: state\ndata: ${JSON.stringify(s)}\n\n`) }); }) }) } });
  const ctx = { console, setTimeout, clearTimeout, TextDecoder, AbortController, performance, Float32Array, URLSearchParams, navigator: { language }, localStorage: kv(store), sessionStorage: kv(session),
    innerWidth: 800, innerHeight: 600, devicePixelRatio: 1, matchMedia: () => ({ matches: false }), requestAnimationFrame: f => { if (f.name !== "frame") f(); }, addEventListener() {}, CSS: { escape: x => x },
    document: { querySelector: $, querySelectorAll: () => [], documentElement: {}, body: el("body"), createElement: t => el(t), activeElement: null },
    fetch: async (url, o = {}) => { calls.push({ url, ...o }); if (answers.length) return answers.shift(); if (url.includes("state")) return stream();
      if (url.includes("chat")) { const l = [...["Bon", "jour"].map(c => ({ choices: [{ delta: { content: c } }] })), { choices: [{ delta: {} }], timings: { predicted_per_second: 200 } }].map(d => `data: ${JSON.stringify(d)}\n`); return { ok: true, body: { getReader: () => ({ read: async () => l.length ? { done: false, value: Buffer.from(l.shift()) } : { done: true } }) } }; }
      return { ok: true, status: 200, json: async () => ({}) }; } };
  ctx.window = ctx;
  vm.runInNewContext(web("home-i18n.js") + "\n" + js, ctx);
  return { $, calls, session, store, ctx, state: async s => { await tick(); push(s); await tick(); }, html: () => $("#models").innerHTML };
}
const tick = () => new Promise(r => setTimeout(r, 5));
const model = (id, x = {}) => ({ id, status: { value: "unloaded" }, parked_mib: null, asleep: false, context_length: 1048576, architecture: { input_modalities: ["text", "image"] }, ...x });
const click = d => ({ target: { closest: () => ({ dataset: d }) } });

(async () => {
  const b = boot(), models = [model("Muse-Glimmer-1.5"), model("Qwen4-35B-A3B", { status: { value: "loaded" } }), model("Qwen4-35B-A3B-Uncensored", { parent: "Qwen4-35B-A3B", uncensored: true, status: { value: "loaded" } })];
  const coming = { "NemoChonk-Nano": "downloading, 43 % of 75.1 GiB", "NemoChonk-Nano-Uncensored": "downloading, 43 % of 75.1 GiB", "Off-Model": "it is off; turn it on in the app's settings (MODELS)", "Muse-Glimmer-1.5": "stale" };
  await b.state({ models, live: { state: "idle", slots: { active: 0 } }, coming });
  assert.equal((b.html().match(/<article/g) || []).length, 3, "two models and one on its way: the pair is one slab, one that is off is none");
  assert.match(b.html(), /Downloading, 43 %/); assert.doesNotMatch(b.html(), /Off-Model|stale/);
  assert.match(b.html(), /data-side="1" aria-checked="false">Uncensored/);

  // the switch for the first read of a long text, on a server that has it
  { const f = boot(), $ = f.$, nano = model("NemoChonk-Nano", { status: { value: "loaded" } }), live = { state: "idle", slots: { active: 0 } };
    await f.state({ models: [nano], live, first_read: { on: false } }); assert.ok(!$("#more").hidden); $("#more").onclick();
    assert.match($("#pair").innerHTML, /Quick answers on long texts[\s\S]*data-k="fast">/); assert.doesNotMatch($("#pair").innerHTML, /data-k="duo"/);
    $("#pair").onchange({ target: { dataset: { k: "fast" }, checked: true } }); assert.match($("#pair").innerHTML, /data-k="fast" checked>/, "at once"); await tick();
    assert.deepEqual(f.calls.filter(c => c.url === "api/first-read").map(c => JSON.parse(c.body)), [{ on: true }]);
    await f.state({ models: [nano], live, first_read: { on: true } }); assert.match($("#pair").innerHTML, /data-k="fast" checked>/); }

  // a model of two machines: offered with the way to join the second one, then its two halves, its place once it is served, and what is said when the other is away
  { const f = boot(), $ = f.$, nano = model("NemoChonk-Nano", { status: { value: "loaded" } }), flash = x => model("NemoChonk-Flash", x), live = { state: "idle", slots: { active: 0 } }, offer = (asked, left) => ({ "NemoChonk-Flash": { duo: true, offer: { gib: 172, context: 262144, video: false, is: "duo", asked, left } } });
    await f.state({ models: [nano], live }); assert.ok($("#more").hidden, "a server without the choice does not show it");
    await f.state({ models: [nano], live, second: { on: false, state: "off" } }); assert.ok(!$("#more").hidden && $("#other").hidden && $("#pair").hidden); assert.doesNotMatch(f.html(), /Flash|two Olares/);
    $("#more").onclick(); assert.ok(!$("#pair").hidden); assert.match($("#pair").innerHTML, /Advanced settings[\s\S]*Two Olares Ones[\s\S]*data-k="duo">/); assert.doesNotMatch($("#pair").innerHTML, /data-k="pair"/);
    $("#pair").onchange({ target: { dataset: { k: "duo" }, checked: true } }); await tick(); assert.deepEqual(f.calls.filter(c => c.url === "api/second").map(c => JSON.parse(c.body)), [{ on: true }]);
    assert.ok(!$("#other").hidden); assert.match($("#pair").innerHTML, /It connects by itself/, "turned on, what to do next is there"); $("#pair").onclick(click({ k: "shut" })); f.calls.length = 0;
    const on = { on: true, address: "10.0.0.2", paired: true, state: "ok", ms: .8, model: "flash", gpu: { used: 1024, total: 24576, temp: 40 } }, posts = () => f.calls.filter(c => c.url === "api/second").map(c => JSON.parse(c.body));
    await f.state({ models: [nano], live, shelf: offer(false, 172), second: { on: true, address: "10.0.0.2", state: "absent", paired: false } });
    assert.match(f.html(), /on two Olares Ones/); assert.match(f.html(), /data-join="1">Connect the second Olares</); assert.doesNotMatch(f.html(), /data-get/); assert.ok(!$("#other").hidden && $("#pair").hidden);
    $("#models").onclick(click({ join: "1" })); assert.ok(!$("#pair").hidden); assert.match($("#pair").innerHTML, /Nothing answers at 10\.0\.0\.2 yet/); assert.match($("#pair").innerHTML, /docs\/thunderbolt\.md/);
    await f.state({ models: [nano], live, shelf: offer(false, 172), second: { on: true, address: "10.0.0.2", state: "absent", paired: false, near: "192.168.1.34" } }); assert.match($("#pair").innerHTML, /Found on the network at 192\.168\.1\.34, but not through the cable[\s\S]*data-k="net">Use the network/);
    $("#pair").onclick(click({ k: "net" })); await tick(); assert.deepEqual(posts(), [{ network: true }]);
    await f.state({ models: [nano], live, shelf: offer(false, 172), second: { ...on, packs: { flash: { state: "off" } }, engine: { phase: "off" } } });
    assert.match(f.html(), /data-get="NemoChonk-Flash">Download, 172 GB/); assert.doesNotMatch($("#pair").innerHTML, /<ol>/); assert.match($("#pair").innerHTML, /1\.0 of 24 GB in use, 40 °C/);
    assert.ok($("#bolt").hidden, "no cable is named that is not there");
    await f.state({ models: [nano], live, second: { ...on, thunderbolt: 80 } }); assert.ok(!$("#bolt").hidden); assert.equal($("#bolt small").textContent, "Thunderbolt 5");
    await f.state({ models: [nano], live, second: { ...on, thunderbolt: 40 } }); assert.equal($("#bolt small").textContent, "Thunderbolt");
    await f.state({ models: [nano], live, second: { ...on, state: "away", thunderbolt: 80 } }); assert.ok($("#bolt").hidden);
    await f.state({ models: [nano], live, coming: { "NemoChonk-Flash": "downloading, 38 % of 172 GiB" }, shelf: offer(true, 107), second: { ...on, packs: { flash: { state: "coming", done: 40e9, total: 100e9, rate: 50e6 } }, engine: { phase: "off" } } });
    assert.match(f.html(), /Downloading, 38 %/); assert.match($("#pair").innerHTML, /Downloading its half, 40 %/); assert.match($("#pair").innerHTML, /50 MB\/s, about 20 min left/);
    const shelf = { "NemoChonk-Flash": { duo: true, gib: 78 } }, packs = { flash: { state: "ready" } };
    await f.state({ models: [nano, flash()], live, shelf, second: { on: true, address: "10.0.0.2", paired: true, state: "away" } });
    assert.match(f.html(), /The second Olares is not connected/); const before = f.calls.length; $("#pair").onclick(click({ k: "shut" })); assert.ok($("#pair").hidden);
    $("#models").onclick(click({ go: "NemoChonk-Flash" })); assert.ok(!$("#pair").hidden, "what to do, not a load that cannot be"); assert.equal(f.calls.slice(before).filter(c => c.url === "v1/load").length, 0);
    await f.state({ models: [nano, flash()], live, shelf, second: { ...on, packs, engine: { phase: "failed", error: "no <room>" } } }); assert.match($("#pair").innerHTML, /no &lt;room&gt;/);
    await f.state({ models: [nano, flash()], live, shelf, second: { ...on, packs, engine: { phase: "off" } } }); $("#models").onclick(click({ go: "NemoChonk-Flash" })); assert.equal(f.calls.filter(c => c.url === "v1/load").length, 1);
    await f.state({ models: [nano, flash({ status: { value: "loading" } })], live: { ...live, load: { percent: 62 } }, shelf, second: { ...on, packs, engine: { phase: "loading", percent: 47 } } }); assert.equal($("#fact").textContent, "This one 62 %, the second 47 %");
    await f.state({ models: [nano, flash()], live, shelf, second: { ...on, state: "forgotten" } }); assert.match($("#pair").innerHTML, /It has forgotten this Olares[\s\S]*data-k="again">Connect again/);
    $("#pair").onclick(click({ k: "again" })); await tick(); assert.deepEqual(posts().at(-1), { forget: true });
    $("#pair").onclick(click({ k: "shut" })); $("#more").onclick(); assert.match($("#pair").innerHTML, /data-k="duo" checked>[\s\S]*data-k="pair">Second Olares<[\s\S]*leaves the list/);
    $("#pair").onchange({ target: { dataset: { k: "duo" }, checked: false } }); await tick(); assert.deepEqual(posts().at(-1), { on: false }); assert.ok($("#other").hidden && !$("#pair").hidden); }

  // the packs that were found: after the app's own, with their size, what memory cannot take, and why one cannot run; a load that fails says so until the next try
  { const f = boot(), found = [model("Hy4.1-flash-NVFP4"), model("Muse-Glimmer-1.5"), model("A-Broken", { status: { value: "failed", error: "no such <tensor>" } })];
    const shelf = { "Hy4.1-flash-NVFP4": { gib: 88.8, found: true, ssd_gib: 9 }, "Muse-Glimmer-1.5": { gib: 18, found: false, ssd_gib: 0 }, "A-Broken": { gib: 3, found: true, ssd_gib: 0 }, "Half": { gib: 80, found: true, ssd_gib: 0, no: ["half", ""] }, "New": { gib: 8, found: true, ssd_gib: 0, no: ["family", "kimi3"] } };
    const s = { models: found, live: { state: "idle", slots: { active: 0 } }, coming: { Half: "it cannot run here: half of a model", New: "it cannot run here: a family" }, shelf };
    await f.state(s);
    const names = [...f.html().matchAll(/<h2>([^<]*)/g)].map(m => m[1]);
    assert.deepEqual(names, ["Muse Glimmer 1.5", "A-Broken", "Hy4.1-flash-NVFP4", "Half", "New"]); assert.equal(f.html().split('class="also"').length, 2, "one heading");
    assert.match(f.html(), /1M context, 89\sGB/); assert.match(f.html(), /9 GB will not fit/); assert.match(f.html(), /no such &lt;tensor&gt;/); assert.match(f.html(), /\(kimi3\)/); assert.doesNotMatch(f.html(), /it cannot run here/);
    assert.ok(!/data-go="(Half|New)"/.test(f.html()), "one that cannot run is no button");
    f.ctx.fetch = async () => ({ ok: false, status: 503, json: async () => ({ error: { message: "out of memory" } }) });
    f.$("#models").onclick(click({ go: "Hy4.1-flash-NVFP4" })); await tick(); assert.match(f.html(), /did not load.*out of memory/s); }

  // the models to download: each with its button, one that is asked for with its progress; before any model the conversation's place says what to do
  { const f = boot(), offer = (gib, is, x = {}) => ({ offer: { gib, is, context: 1048576, video: true, asked: false, left: gib, ...x } }), sent = () => JSON.parse(f.calls.filter(c => c.url === "api/model-download").pop().body);
    const shelf = { "NemoChonk-Nano": offer(55, "large", { short: 7 }), "Qwen4-35B-A3B": offer(32, "fast", { left: 20 }), "Muse-Glimmer-1.5": offer(18, "light") }, coming = { "Muse-Glimmer-1.5": "it is not downloaded" }, s = { models: [], live: { state: "starting" }, startup: { state: "waiting" }, coming, shelf };
    await f.state(s); assert.deepEqual([...f.html().matchAll(/<h2>([^<]*)/g)].map(m => m[1]), ["Muse Glimmer 1.5", "Qwen4 35B-A3B", "NemoChonk Nano"]);
    assert.match(f.html(), /Download, 18 GB/); assert.match(f.html(), /Resume, 20 GB left/); assert.match(f.html(), /7 GB of disk space missing/); assert.ok(!f.html().includes('data-get="NemoChonk-Nano"')); assert.match(f.$("#log").innerHTML, /models you want/);
    f.$("#models").onclick(click({ get: "Muse-Glimmer-1.5" })); assert.deepEqual(sent(), { model: "Muse-Glimmer-1.5" }); assert.match(f.html(), /data-halt="Muse-Glimmer-1.5"/);
    shelf["Muse-Glimmer-1.5"].offer.asked = shelf["Qwen4-35B-A3B"].offer.asked = true; coming["Muse-Glimmer-1.5"] = "downloading, 43 % of 18.0 GiB"; await f.state(s); assert.match(f.html(), /Downloading, 43 %/); assert.match(f.html(), /Waiting its turn/); assert.match(f.$("#now").textContent, /Muse/);
    f.$("#models").onclick(click({ halt: "Muse-Glimmer-1.5" })); assert.deepEqual(sent(), { model: "Muse-Glimmer-1.5", stop: true });
    await f.state({ ...s, models: [model("Muse-Glimmer-1.5", { status: { value: "loaded" } })], startup: undefined }); assert.ok(!f.html().includes('data-halt="Muse')); assert.doesNotMatch(f.$("#log").innerHTML, /models you want/); }

  // the settings: opened from a slab without loading it, in the conversation's place; what is sent is what was changed
  { const f = boot(), usual = { context: 262144, pictures: true, kv: "int8", slots: 1, effort: null, temperature: null, cache_mib: 0 }, set = { now: { ...usual }, usual, max: 1048576, sees: true, slots: true, cache: false, kib: { int8: 9.2, nvfp4: 5.8 }, resident: null };
    const hy = model("Hy4.1-flash-NVFP4", { kv: { supported: ["fp16", "int8", "fp8", "nvfp4"], default: "fp16" }, reasoning: { supported_efforts: ["high", "low", "none"], default_effort: "high" } });
    const s = { models: [model("Muse-Glimmer-1.5", { status: { value: "loaded" } }), hy], live: { state: "idle", slots: { active: 0 } }, shelf: { "Hy4.1-flash-NVFP4": { gib: 88, ssd_gib: 0, set } } }, T = () => f.$("#tune").innerHTML;
    const press = d => f.$("#tune").onclick(click(d)), open = () => f.$("#models").onclick(click({ set: "Hy4.1-flash-NVFP4" })), sent = () => JSON.parse(f.calls.filter(c => c.url === "api/model-settings").pop().body);
    await f.state(s); assert.equal(f.html().split('class="gear"').length, 2); open(); assert.ok(!f.$("#tune").hidden); assert.ok(f.ctx.document.body.classList.contains("tuning"));
    assert.match(T(), /class="big">256K/); assert.match(T(), /about 660 pages/); assert.match(T(), /takes 2\.3 GB/); assert.match(T(), /data-v="usual" aria-pressed="true"/); assert.doesNotMatch(T(), /data-v="fp8"/); assert.ok(!f.calls.some(c => c.url === "v1/load"));
    f.$("#tune").oninput({ target: { dataset: { k: "context" }, value: "6" } }); assert.match(T(), /class="big">1M/); press({ k: "kv", v: "nvfp4" }); assert.match(T(), /takes 5\.8 GB/); assert.match(T(), /data-v="long" aria-pressed="true"/);
    press({ k: "effort", v: "low" }); press({ k: "temperature", v: "0.3" }); f.$("#tune").oninput({ target: { dataset: { k: "pictures" }, checked: false } }); await f.state(s); assert.match(T(), /class="big">1M/);
    // the explanations: one at a time, in the order of the tour, with the setting itself to play with; the cache is none of this model's
    const L = () => f.$("#lesson").innerHTML; press({ k: "why", v: "context" }); assert.ok(!f.$("#lesson").hidden); assert.match(L(), /Its desk/); assert.match(L(), /data-k="context" data-v="1048576" aria-checked="true"/); assert.equal(L().split('class="dot"').length - 1, 6);
    f.$("#lesson").onclick(click({ k: "context", v: "65536" })); assert.match(T(), /class="big">64K/); f.$("#lesson").onclick(click({ k: "context", v: "1048576" })); f.$("#lesson").onclick(click({ k: "why", v: "pictures" })); assert.match(L(), /Opening its eyes/); assert.match(L(), /data-k="learnt"/); f.$("#lesson").onclick(click({ k: "learnt" })); assert.ok(f.$("#lesson").hidden); assert.ok(!f.$("#tune").hidden);
    press({ k: "apply" }); await tick(); assert.deepEqual(sent(), { model: "Hy4.1-flash-NVFP4", context: 1048576, pictures: false, kv: "nvfp4", effort: "low", temperature: .3 }); assert.ok(f.$("#tune").hidden); assert.match(f.html(), /slab can-set ld/);
    open(); press({ k: "kit", v: "fast" }); assert.match(T(), /class="big">64K/); press({ k: "effort", v: "high" }); press({ k: "kv", v: "int8" }); press({ k: "apply" }); await tick(); assert.deepEqual(sent(), { model: "Hy4.1-flash-NVFP4", context: 65536 }, "back on the model's own is no setting");
    await f.state(s); hy.status.value = "loaded"; s.models[0].status.value = "unloaded"; await f.state(s); open(); press({ k: "effort", v: "none" }); assert.match(T(), /without a restart/); press({ k: "apply" }); await tick(); assert.deepEqual(sent(), { model: "Hy4.1-flash-NVFP4", effort: "none" }); assert.doesNotMatch(f.html(), /slab can-set on ld/);
    open(); press({ k: "shut" }); assert.ok(f.$("#tune").hidden); }

  // the switch changes the name a question goes to, with no load
  b.$("#models").onclick(click({ side: "1" }));
  assert.equal(b.store["anaelith.uncensored"], "1"); assert.ok(b.ctx.document.body.classList.contains("hot"));
  b.$("#text").value = "Salut"; await b.$("#ask").requestSubmit();
  const q = b.calls.find(c => c.url === "v1/chat/completions"), sent = JSON.parse(q.body);
  assert.equal(sent.model, "Qwen4-35B-A3B-Uncensored"); assert.deepEqual(sent.messages, [{ role: "user", content: "Salut" }]);
  assert.match(b.$("#log").children[1].innerHTML, /Bonjour[\s\S]*200 tokens per second/);
  assert.ok(!b.calls.some(c => c.url === "v1/load"));

  // a click on another model loads it, once
  b.$("#models").onclick(click({ go: "Muse-Glimmer-1.5" })); b.$("#models").onclick(click({ go: "Muse-Glimmer-1.5" }));
  assert.deepEqual(b.calls.filter(c => c.url === "v1/load").map(c => JSON.parse(c.body)), [{ model: "Muse-Glimmer-1.5" }]);
  assert.ok(!b.ctx.document.body.classList.contains("hot"), "Muse has one side only");

  // a server with a key: the form, then the key on every request; a wrong one is said
  const k = boot({ answers: [{ status: 401 }, { status: 401 }], store: { "basalt-lang": "ar" } }); await tick();
  assert.equal(k.ctx.document.documentElement.dir, "rtl");
  assert.match(k.$("#log").innerHTML, /type="password"/);
  k.$("#key input").value = "k3y"; k.$("#key").onsubmit({ preventDefault() {} }); await tick();
  assert.match(k.$("#log").innerHTML, /role="alert"/);
  k.$("#key").onsubmit({ preventDefault() {} }); await tick();
  assert.equal(k.calls.at(-1).headers.Authorization, "Bearer k3y"); assert.equal(k.session["basalt.key"], "k3y");
  assert.doesNotMatch(k.$("#log").innerHTML, /password/);

  // the 3D centre: without WebGL 2 it is null and the page draws its ring; every value its shaders ask for is set
  const coreSrc = web("home-core.js"), cx = { window: {}, console }; vm.runInNewContext(coreSrc, cx);
  assert.equal(cx.window.HomeCore({ getContext: () => null }), null); assert.equal(cx.window.HomeCore({}), null);
  const asked = [...coreSrc.matchAll(/uniform (?:float|vec\d|mat4|sampler2D) ([\w, ]+);/g)].flatMap(m => m[1].split(/, */));
  for (const n of asked) assert.ok(new RegExp(`\\b(u|v)\\.${n}\\b|[{ ,]${n}[,:}]`).test(coreSrc.slice(coreSrc.indexOf("return {\n"))), `uniform ${n} is never set`);
  // on a stand-in for WebGL 2: the rings that stand follow the share of the model that is loaded, all of them once it is ready, and the rest moves too
  const set = {}, glx = new Proxy({}, { get: (_t, k) => k === "getProgramParameter" ? (_p, w) => w === "ACTIVE_UNIFORMS" ? asked.length : true : k === "getActiveUniform" ? (_p, i) => ({ name: asked[i] }) : k === "getUniformLocation" ? (_p, n) => n
    : k === "uniform1f" ? (n, v) => { set[n] = v; } : k === "isContextLost" ? () => false : k === "getParameter" ? () => 4 : /^[A-Z]/.test(k) ? k : () => ({}) });
  const cx2 = { window: { devicePixelRatio: 1 }, console }; vm.runInNewContext(coreSrc, cx2); const c3 = cx2.window.HomeCore({ getContext: () => glx, style: {} }); c3.place(300, 300, 250);
  const run = (s, secs) => { for (let i = 0; i < secs * 60; i++) c3.frame(i * 16.7, 1 / 60, { on: true, busy: false, loading: false, hot: false, speed: 0, still: false, grow: 1, ...s }); return set.used; };
  assert.ok(run({ fill: 1 }, 6) >= 25, "a model that is ready fills the arena"); assert.ok(set.fresh > .9 && set.awake > .9);
  assert.ok(run({ fill: 0, loading: true }, 5) < .1, "it empties"); assert.ok(set.load > .9); const mid = run({ fill: .5, loading: true }, 5); assert.ok(mid > 13 && mid < 18, `half of the blocks: ${mid}`);
  assert.ok(run({ fill: .99, loading: true }, 5) < 24, "not full before it is ready"); run({ fill: 1, busy: true }, 5); assert.ok(set.busy > .9);
  assert.ok(html.indexOf("home-core.js") < html.indexOf("web/home.js"), "the centre is loaded before the page asks for it");

  // split ports: the questions go to the API's address
  assert.match(js, /\$\{API\}v1\/chat\/completions/);
  console.log("home page: ok"); process.exit(0);
})().catch(e => { console.error(e); process.exit(1); });
