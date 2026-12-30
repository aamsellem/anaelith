"use strict";
/* The home page's centre: the model on the card, as an arena of blocks around the mark, in WebGL 2, no library. It holds as much of the arena as is loaded:
   the blocks stand up ring after ring while it is read in, at 50 % half the blocks stand, and the arena is full when the model is ready. While it writes,
   waves leave the centre, faster with the speed.
   The mark is the lamp: the faces turned to it take its light, of the arena's own colour. A change of side (censored or not) runs outwards as a front of the new colour.
   HomeCore(canvas) gives { place(cx, cy, radius), edge(angle, r): a point of the floor on the page, from the centre, in radii; the outer edge without r, frame(now, dt, state) }, or null where WebGL 2 is missing. */
window.HomeCore = canvas => {
  const gl = canvas.getContext && canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false, powerPreference: "low-power" });
  if (!gl || !gl.createVertexArray) return null;
  const WIDE = 1.42, TALL = 1.12, INNER = .44;        // the picture's half width and height, and the arena's hole, in radii

  const VS = `#version 300 es
  layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec4 c;   // corner, normal; cell: ring, angle, two random numbers
  uniform mat4 view; uniform float rings, used, turn, flow, busy, load, time, front, fresh, part, plan; uniform vec2 cell;
  out vec3 at, nn; out float up, lit, side, wave, h1, held; out vec2 rnd;
  float bump(float x, float w) { return exp(-x * x / (w * w)); }
  void main() {
    float r01 = (c.x + .5) / rings, r = mix(${INNER}, 1., r01), a = c.y + turn, dr = (1. - ${INNER}) / rings;
    float full = clamp(used - c.x, 0., 1.), on = smoothstep(0., .25, full * 1.25 - fract(c.y / 6.2832) * .95);     // the last ring fills round
    float sky = pow(c.z, 3.) * .13 + .035 + .05 * pow(.5 + .5 * sin(c.y * 6. + c.x * .55 + time * .12), 3.) * c.w;
    float ph = r * 17. - flow + .22 * sin(c.y * 5. + time * .4), ring = pow(.5 + .5 * sin(ph), 9.) * busy * (1.1 - .45 * r01);
    float breath = .018 * sin(r * 7. - time * .9) * sin(c.y * 3. + time * .23);
    float sweep = pow(.5 + .5 * cos(c.y - time * 2.6 + c.x * .16), 14.), edge = load * (bump(c.x + .5 - used, 1.8) * .75 + .5 * sweep * on);   // a load at work: the last ring, and a beam that turns
    held = plan * smoothstep(-.05, .05, c.x + fract(c.y / 6.2832) - part);      // the settings' plan: from ring part on, the blocks are the context's
    float h = mix(.006, max(.012, sky * fresh + breath + ring * .15 + edge * .16 + held * (.045 + .02 * sin(c.y * 9. - time * 1.4))), on);
    float ca = cos(a), sa = sin(a); vec3 q = vec3(p.x * cell.y * r, (p.y + .5) * h, p.z * dr * cell.x);
    vec3 w = vec3(ca * (r + q.z) - sa * q.x, q.y, sa * (r + q.z) + ca * q.x);
    nn = vec3(ca * n.z - sa * n.x, n.y, sa * n.z + ca * n.x); at = w; up = p.y + .5; lit = max(on, load * sweep * .5); wave = ring + edge * 1.3; h1 = h; rnd = c.zw;
    side = smoothstep(-.06, .06, front - r + (c.z - .5) * .1); gl_Position = view * vec4(w, 1.);
  }`;
  const FS = `#version 300 es
  precision highp float; in vec3 at, nn; in float up, lit, side, wave, h1, held; in vec2 rnd; uniform vec3 was, now, deepWas, deepNow, eye, shine; uniform float awake, front; out vec4 o;
  void main() {
    vec3 col = mix(was, now, side), deep = mix(deepWas, deepNow, side), n = normalize(nn), v = normalize(eye - at);
    vec3 lamp = vec3(0., .34, 0.) - at; float d = length(lamp); vec3 l = lamp / d;
    float top = step(.5, n.y), warm = max(dot(n, l), 0.) * awake * .16 / (d * d + .05), rim = pow(1. - max(dot(n, v), 0.), 3.);
    vec3 stone = vec3(.055, .088, .102);
    float glow = top * (.07 + .5 * pow(rnd.x, 3.) * rnd.y + .62 * wave) + (1. - top) * pow(up, 4.) * (.07 + .42 * wave + h1 * .9);
    vec3 c = stone * (.45 + .75 * top + .35 * rim) + deep * lit * (.06 + .5 * h1 + .28 * up * (1. - top)) + col * glow * lit + shine * warm * (.35 + .65 * lit);
    c = mix(c, vec3(.9, .95, 1.) * (.12 + .62 * top * (.45 + .55 * rnd.x) + .55 * (1. - top) * pow(up, 2.5)) + shine * warm * .4, held * lit);
    c += vec3(1., .97, .92) * pow(max(wave - .62, 0.), 2.) * top * 1.3 + col * lit * exp(-pow((front - length(at.xz)) * 14., 2.)) * .9 * step(front, 1.25);
    float mist = smoothstep(-1.25, .9, at.z); c = mix(c * .62 + vec3(.03, .05, .058), c, mist);
    o = vec4(c, 1.);
  }`;
  const QUAD = `#version 300 es
  out vec2 u; void main() { u = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(u * 2. - 1., 0., 1.); }`;
  const BLUR = `#version 300 es
  precision highp float; in vec2 u; uniform sampler2D t; uniform vec2 d; uniform float cut; out vec4 o;
  void main() { vec3 s = vec3(0.); float w = 0.; for (int i = -7; i <= 7; i++) { float k = exp(-float(i * i) / 18.); vec3 c = texture(t, u + d * float(i)).rgb; s += max(c - cut, 0.) * k; w += k; } o = vec4(s / w, 1.); }`;
  const MIX = `#version 300 es
  precision highp float; in vec2 u; uniform sampler2D t, b1, b2; uniform float grow; out vec4 o;
  void main() { vec4 c = texture(t, u); vec3 b = texture(b1, u).rgb * .6 + texture(b2, u).rgb * .85; vec2 e = abs(u - .5) * 2.; float f = (1. - smoothstep(.8, 1., e.x)) * (1. - smoothstep(.8, 1., e.y));
    c.rgb = c.rgb / (1. + c.rgb * .22); o = vec4(c.rgb + b * f, c.a) * grow; }`;
  const program = (v, f) => {
    const p = gl.createProgram(); for (const [k, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const x = gl.createShader(k); gl.shaderSource(x, s); gl.compileShader(x); gl.attachShader(p, x); }
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || "shader"); const u = {}; for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i--;) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); } return { p, u };
  };
  let arena, blur, mixer; try { arena = program(VS, FS); blur = program(QUAD, BLUR); mixer = program(QUAD, MIX); } catch (e) { console.warn("home core:", e.message); return null; }

  /* a box without its floor, and the cells: rings cut by twelve avenues */
  const box = []; const face = (n, a, b) => { const s = [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]; for (const [i, j] of s) box.push(...n.map((v, k) => .5 * (v + a[k] * i + b[k] * j)), ...n); };
  face([0, 1, 0], [1, 0, 0], [0, 0, 1]); face([1, 0, 0], [0, 1, 0], [0, 0, 1]); face([-1, 0, 0], [0, 1, 0], [0, 0, 1]); face([0, 0, 1], [1, 0, 0], [0, 1, 0]); face([0, 0, -1], [1, 0, 0], [0, 1, 0]);
  const vao = gl.createVertexArray(), cells = gl.createBuffer(); gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(box), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
  gl.bindBuffer(gl.ARRAY_BUFFER, cells); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 16, 0); gl.vertexAttribDivisor(2, 1); gl.bindVertexArray(null); const none = gl.createVertexArray();
  let count = 0; const PITCH = .0295, rings = 24, before = [0];      // before[i]: the share of the blocks that stand in the rings inside ring i
  function build(n) {
    const out = []; let k = 1; const rnd = () => { k = Math.imul(k ^ k >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0; const x = Math.imul(k ^ k >>> 13, 0x297a2d39); return ((x ^ x >>> 16) >>> 0) / 4294967296; };
    for (let i = 0; i < n; i++) { const r = INNER + (1 - INNER) * (i + .5) / n, per = Math.max(3, Math.round(r * Math.PI * 2 / 12 / PITCH)); for (let s = 0; s < 12; s++) for (let j = 0; j < per; j++) out.push(i, (s + .055 / r * .5 + (1 - .055 / r) * (j + .5) / per) * Math.PI / 6, rnd(), rnd()); }
    count = out.length / 4; const per = Array(n).fill(0); for (let i = 0; i < out.length; i += 4) per[out[i]]++; per.forEach((v, i) => { before[i + 1] = before[i] + v / count; }); gl.bindBuffer(gl.ARRAY_BUFFER, cells); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(out), gl.STATIC_DRAW);
  }

  build(rings);
  const ringsFor = share => { if (share >= .9995) return rings + 1; let i = 0; while (i < rings - 1 && before[i + 1] <= share) i++; return i + (share - before[i]) / (before[i + 1] - before[i]); };

  /* the camera: fixed, from the front and above */
  const TILT = .62, FAR = 4.4, eye = [0, Math.sin(TILT) * FAR, Math.cos(TILT) * FAR], view = (() => {
    const s = Math.sin(TILT), c = Math.cos(TILT), fx = FAR / WIDE, fy = FAR / TALL, near = 1, far = 9, A = -(far + near) / (far - near), B = -2 * far * near / (far - near);
    // camera space: x, y c - z s, y s + z c - FAR; then the projection
    return new Float32Array([fx, 0, 0, 0, 0, fy * c, A * s, -s, 0, -fy * s, A * c, -c, 0, 0, -A * FAR + B, FAR]);
  })();

  let W = 0, H = 0, ms, tex, fbo, soft = [];
  const target = (w, h) => { const t = gl.createTexture(), f = gl.createFramebuffer(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h); for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, f, w, h }; };
  const drop = x => { if (x) { gl.deleteTexture(x.t); gl.deleteFramebuffer(x.f); } };
  function size(w, h) {
    if (w === W && h === H || !w || !h) return; W = canvas.width = w; H = canvas.height = h; drop(tex); soft.forEach(drop); if (ms) { gl.deleteFramebuffer(ms.f); gl.deleteRenderbuffer(ms.c); gl.deleteRenderbuffer(ms.d); }
    tex = target(w, h); soft = [2, 2, 6, 6].map(k => target(Math.max(1, w / k | 0), Math.max(1, h / k | 0))); const n = Math.min(4, gl.getParameter(gl.MAX_SAMPLES)); ms = { f: gl.createFramebuffer(), c: gl.createRenderbuffer(), d: gl.createRenderbuffer() }; gl.bindFramebuffer(gl.FRAMEBUFFER, ms.f);
    for (const [b, f, a] of [[ms.c, gl.RGBA8, gl.COLOR_ATTACHMENT0], [ms.d, gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT]]) { gl.bindRenderbuffer(gl.RENDERBUFFER, b); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, n, f, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, a, gl.RENDERBUFFER, b); }
  }
  const full = (to, prog, set) => { gl.bindFramebuffer(gl.FRAMEBUFFER, to ? to.f : null); gl.viewport(0, 0, to ? to.w : W, to ? to.h : H); gl.useProgram(prog.p); set(prog.u); gl.bindVertexArray(none); gl.drawArrays(gl.TRIANGLES, 0, 3); };
  const bind = (i, t, u) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(u, i); };

  let slow = 0, sharp = 2, box1 = null;             // a card that cannot keep up gets fewer pixels
  let shown = false, half = 0, fill = 0, part = 30, plan = 0, busy = 0, load = 0, flow = 0, turn = 0, awake = 0, fresh = 0, speed = 0, hot = null, front = 2, heat = 0;
  const COOL = [[.42, .92, .9], [.07, .47, .53]], EMBER = [[1, .54, .235], [.62, .13, .3]];
  return {
    edge(a, r = 1.004) { const x = Math.cos(a) * r, z = Math.sin(a) * r, y = .03, k = FAR / (FAR - y * Math.sin(TILT) - z * Math.cos(TILT)); return [x * k, (z * Math.sin(TILT) - y * Math.cos(TILT)) * k]; },
    place(cx, cy, r) { box1 = [cx, cy, r]; const d = Math.min(sharp, window.devicePixelRatio || 1), w = r * 2 * WIDE, h = r * 2 * TALL; shown = r > 60; canvas.style.display = shown ? "" : "none"; if (!shown) return; Object.assign(canvas.style, { left: `${cx - w / 2}px`, top: `${cy - h / 2}px`, width: `${w}px`, height: `${h}px` }); size(Math.round(w * d), Math.round(h * d)); },
    /* s: { fill: 0..1, how much of the model is loaded; on: a model is on the card; busy, loading, hot: booleans; speed: tokens a second; part: with the settings open, the share of the arena where the context's blocks begin, else null; still: no motion asked; grow: 0..1 */
    frame(now, dt, s) {
      if (!shown || !W || gl.isContextLost()) return;
      if (!s.still) { slow += (dt - slow) * .02; if (slow > .027 && sharp > .75) { sharp = sharp > 1 ? 1 : .75; slow = 0; this.place(...box1); } }
      // the server says the share once a second: two soft steps in a row make one even rise of it
      const near = (v, t, k) => v + (t - v) * (s.still ? 1 : 1 - Math.exp(-dt / k)); half = near(half, s.fill, .38); fill = near(fill, half, .38); if (s.fill === 1 && fill > .997) fill = half = 1; const used = ringsFor(fill);
      plan = near(plan, s.part == null ? 0 : 1, .3); if (s.part != null) part = plan < .02 ? ringsFor(s.part) : near(part, ringsFor(s.part), .22);
      busy = near(busy, s.busy ? 1 : 0, .6); load = near(load, s.loading ? 1 : 0, .4); awake = near(awake, s.on ? 1 : .25, .8); fresh = near(fresh, s.on || s.loading ? 1 : .35, .9);
      speed = near(speed, s.busy ? 2.4 + Math.log2(1 + (s.speed || 0) / 30) * 1.5 : 1.6, .8); if (!s.still) { flow = (flow + dt * speed) % (Math.PI * 2 * 64); turn += dt * .018; }
      if (hot === null) hot = s.hot; if (hot !== s.hot) { hot = s.hot; front = .3; } front = s.still ? 2 : Math.min(2, front + dt * .95); const to = hot ? EMBER : COOL, from = hot ? COOL : EMBER;
      heat = near(heat, hot ? 1 : 0, .25); const shine = [.4, .93, .93].map((v, i) => v + ([1, .5, .2][i] - v) * heat);
      gl.bindFramebuffer(gl.FRAMEBUFFER, ms.f); gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const u = arena.u; gl.useProgram(arena.p); gl.uniformMatrix4fv(u.view, false, view); gl.uniform2f(u.cell, .74, PITCH * .78); gl.uniform3fv(u.eye, eye); gl.uniform3fv(u.shine, shine);
      for (const [k, v] of Object.entries({ rings, used, turn, flow, busy, load, fresh, awake, front, part, plan, time: s.still ? 0 : now / 1000 % 5000 })) if (u[k]) gl.uniform1f(u[k], v);
      gl.uniform3fv(u.now, to[0]); gl.uniform3fv(u.deepNow, to[1]); gl.uniform3fv(u.was, from[0]); gl.uniform3fv(u.deepWas, from[1]); gl.bindVertexArray(vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, 30, count);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, ms.f); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, tex.f); gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT, gl.NEAREST); gl.disable(gl.DEPTH_TEST);
      const pass = (a, b, dx, dy, cut) => full(b, blur, v => { bind(0, a.t, v.t); gl.uniform2f(v.d, dx / b.w, dy / b.h); gl.uniform1f(v.cut, cut); });
      pass(tex, soft[0], 1, 0, .36); pass(soft[0], soft[1], 0, 1, 0); pass(soft[1], soft[2], 1, 0, 0); pass(soft[2], soft[3], 0, 1, 0);
      gl.clearColor(0, 0, 0, 0); full(null, mixer, v => { bind(0, tex.t, v.t); bind(1, soft[1].t, v.b1); bind(2, soft[3].t, v.b2); gl.uniform1f(v.grow, s.grow); });
    }
  };
};
