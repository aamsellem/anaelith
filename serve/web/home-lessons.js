"use strict";
/* The home page's explanations of a model's settings: for each, a scene from everyday life drawn on a canvas, which follows the setting while it is played with.
   HomeLessons[key](c, w, h, v, s, k, lit): the context, its size, the setting's level (0..1, for `slots` the number), the time in seconds, how far the scene has come in
   (0..1) and the page's light. The words are in web/home-i18n.js: l_KEY (the picture), l_KEY_is, l_KEY_less, l_KEY_more. */
window.HomeLessons = (() => {
  const WHITE = [255, 255, 255], COLD = [150, 182, 190], WARM = [255, 205, 140];
  const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${Math.max(0, a)})`, mix = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k), clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), soft = x => { x = clamp(x); return x * x * (3 - 2 * x); };
  const seed = i => { const x = Math.sin(i * 127.1 + 11.7) * 43758.5453; return x - Math.floor(x); };
  const glow = (c, x, y, r, col, a) => { const g = c.createRadialGradient(x, y, 0, x, y, r); g.addColorStop(0, rgba(col, a)); g.addColorStop(.35, rgba(col, a * .32)); g.addColorStop(1, rgba(col, 0)); c.fillStyle = g; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); };
  const spark = (c, x, y, r, col) => { glow(c, x, y, r * 6, col, .55); c.beginPath(); c.arc(x, y, r, 0, 7); c.fillStyle = "#fff"; c.fill(); };
  const poly = (c, p, fill, line, wide = 1) => { c.beginPath(); p.forEach((q, i) => i ? c.lineTo(q[0], q[1]) : c.moveTo(q[0], q[1])); c.closePath(); if (fill) { c.fillStyle = fill; c.fill(); } if (line) { c.strokeStyle = line; c.lineWidth = wide; c.stroke(); } };
  const line = (c, p, col, wide = 1) => { c.beginPath(); p.forEach((q, i) => i ? c.lineTo(q[0], q[1]) : c.moveTo(q[0], q[1])); c.strokeStyle = col; c.lineWidth = wide; c.stroke(); };
  return {
    /* a desk seen from above its edge: the pages the model has under its eyes, and the lamp that reads them */
    context(c, w, h, v, s, k, lit) {
      const cx = w / 2, cy = h * .56, N = 300, n = 7 + v * v * (N - 7), R = Math.min(w * .47, h * .86), lamp = s * .55, lx = Math.cos(lamp) * .62, lz = Math.sin(lamp * 1.31) * .62; glow(c, cx + lx * R, cy + lz * R * .42, R * .5, lit, .2 * k);
      const all = []; for (let i = 0; i < Math.ceil(n); i++) { const a = i * 2.39996, r = Math.sqrt((i + .6) / N) * .98; all.push([Math.cos(a) * r, Math.sin(a) * r, i]); } all.sort((a, b) => a[1] - b[1]);
      for (const [x, z, i] of all) {
        const come = clamp(n - i) * soft(k * 1.8 - r01(i, N) * .8), size = R * .043 * (1 + z * .22), X = cx + x * R, Y = cy + z * R * .44 - (1 - come) * h * .42, t = (seed(i) - .5) * .7, near = Math.exp(-((x - lx) ** 2 + (z - lz) ** 2) * 9), C = Math.cos(t), S = Math.sin(t);
        const at = (u, q) => [X + (u * C - q * S) * size, Y + (u * S + q * C) * size * .52]; poly(c, [at(-1, -1.35), at(1, -1.35), at(1, 1.35), at(-1, 1.35)], rgba(mix(lit, WHITE, near), (.1 + near * .55) * come), rgba(mix(lit, WHITE, near * .6), (.36 + near * .5) * come), .8);
        if (size > 6.5) for (let j = 0; j < 4; j++) line(c, [at(-.62, -.85 + j * .52), at(j === 3 ? .1 : .62, -.85 + j * .52)], rgba(mix(COLD, [18, 40, 46], near), (.3 + near * .4) * come), .9);
      }
    },
    /* ideas like stars: before it answers, the thought goes and sees more or fewer of them */
    effort(c, w, h, v, s, k, lit) {
      const at = [[.13, .56], [.27, .28], [.33, .76], [.45, .47], [.5, .17], [.57, .82], [.66, .33], [.71, .63]].map(([x, y], i) => [x * w + Math.sin(s * .5 + i * 2) * 5, y * h + Math.cos(s * .43 + i * 3) * 5]), way = [[], [3], [1, 3], [1, 2, 3, 6], [1, 2, 3, 4, 6, 7], [1, 4, 3, 2, 5, 7, 6]][Math.round(clamp(v) * 5)], end = [w * .88, h * .5], stops = [at[0], ...way.map(i => at[i]), end], N = stops.length - 1;
      for (let i = 1; i < 8; i++) for (let j = i + 1; j < 8; j++) if (Math.hypot(at[i][0] - at[j][0], at[i][1] - at[j][1]) < w * .27) line(c, [at[i], at[j]], rgba(COLD, .2 * k));
      const turn = (s / (1.5 + N * .62)) % 1 * 1.22, pos = Math.min(1, turn) * N, done = turn >= 1 ? soft((turn - 1) / .1) * (1 - soft((turn - 1.17) / .05)) : 0;
      const curve = (i, u) => { const a = stops[i], b = stops[i + 1], mx = (a[0] + b[0]) / 2 - (b[1] - a[1]) * .22, my = (a[1] + b[1]) / 2 + (b[0] - a[0]) * .22 * (i % 2 ? 1 : -1), q = 1 - u; return [q * q * a[0] + 2 * q * u * mx + u * u * b[0], q * q * a[1] + 2 * q * u * my + u * u * b[1]]; };
      for (let i = 0; i < N; i++) { const p = []; for (let j = 0; j <= 24; j++) p.push(curve(i, j / 24)); line(c, p, rgba(lit, .2 * k), 1.2); const f = clamp(pos - i); if (f > 0) { const q = []; for (let j = 0; j <= 24; j++) q.push(curve(i, f * j / 24)); line(c, q, rgba(lit, .85 * k), 2); } }
      for (let i = 0; i < 8; i++) { const o = i ? way.indexOf(i) + 1 : 0, seen = i ? o && pos > o - .02 ? 1 : 0 : 1, since = seen && i ? clamp(pos - o) : 1, r = i ? 4.5 + 3.5 * seen : 6; if (seen) { glow(c, at[i][0], at[i][1], 34, i ? WARM : lit, .5 * k); if (since < 1) { c.beginPath(); c.arc(at[i][0], at[i][1], r + since * 34, 0, 7); c.strokeStyle = rgba(WARM, (1 - since) * .8 * k); c.lineWidth = 1.4; c.stroke(); } } c.beginPath(); c.arc(at[i][0], at[i][1], r, 0, 7); c.fillStyle = seen ? rgba(mix(i ? WARM : lit, WHITE, .5), k) : rgba(COLD, .55 * k); c.fill(); }
      const full = 9 + N * 3.4, rays = 6 + N * 2; glow(c, end[0], end[1], 26 + done * full * 4, lit, (.25 + done * .6) * k); for (let i = 0; i < rays; i++) { const a = i / rays * Math.PI * 2 + s * .2, r = 9 + done * full * (i % 2 ? .75 : 1.25); line(c, [[end[0] + Math.cos(a) * 8, end[1] + Math.sin(a) * 8], [end[0] + Math.cos(a) * r, end[1] + Math.sin(a) * r]], rgba(mix(lit, WHITE, .5), (.3 + .7 * done) * k), 1.6); } c.beginPath(); c.arc(end[0], end[1], 6 + done * 3, 0, 7); c.fillStyle = rgba(WHITE, (.45 + .55 * done) * k); c.fill();
      if (turn < 1) { const i = Math.min(N - 1, Math.floor(pos)), p = curve(i, pos - i); spark(c, p[0], p[1], 5 * k, lit); }
    },
    /* a stave: the notes keep to its lines, or play with them */
    temperature(c, w, h, v, s, k, lit) {
      const gap = h * .088, mid = h * .5, wave = (x, l) => mid + (l - 2) * gap * (1 + v * .18 * Math.sin(x / w * 5 + s * .6)) + v * v * h * .13 * Math.sin(x / w * (5 + l * .5) - s * 1.1 + l * .4) * Math.sin(x / w * Math.PI);
      for (let l = 0; l < 5; l++) { const p = []; for (let x = w * .04; x <= w * .96 * k + w * .04 * (1 - k); x += 6) p.push([x, wave(x, l)]); if (p.length > 1) line(c, p, rgba(lit, .3 + .12 * v), 1.3); }
      const n = 13; for (let i = -1; i < n; i++) {
        const cyc = Math.floor(s * .28 + (i + 1) / n), x = (((i / n + s * .28 / 1) % 1) + 1) % 1 * w * .92 + w * .04, e = soft(Math.min(x, w - x) / (w * .1)) * k, id = i * 7 + cyc * 13, plain = [4, 3, 2, 1, 2, 3][(((i % 6) + 6) % 6)], free = seed(id) * 5.2 - .3, l = plain + (free - plain) * v * v, y = wave(x, clamp(l, 0, 4)) + (l < 0 ? l : l > 4 ? l - 4 : 0) * gap + v * v * Math.sin(s * 3 + id) * 6, col = v > .7 && seed(id + 3) > .5 ? WARM : lit, hit = Math.exp(-(((x - w * .5) / (w * .035)) ** 2));
        glow(c, x, y, 20 + hit * 26, col, (.35 + hit * .5) * e); c.save(); c.translate(x, y); c.rotate(-.35 + v * v * (seed(id + 9) - .5) * 1.4); c.beginPath(); c.ellipse(0, 0, gap * .46, gap * .33, 0, 0, 7); c.fillStyle = rgba(mix(col, WHITE, .45 + hit * .55), e); c.fill(); line(c, [[gap * .42, 0], [gap * .42, -gap * 2.1]], rgba(mix(col, WHITE, .3), .9 * e), 1.8); if (seed(id + 5) < .25 + v * .4) line(c, [[gap * .42, -gap * 2.1], [gap * .95, -gap * 1.55], [gap * .8, -gap * 1.1]], rgba(mix(col, WHITE, .3), .9 * e), 1.8); c.restore();
        if (v > .7) for (let j = 0; j < 3; j++) { const u = (s * .8 + seed(id + j * 4)) % 1; c.beginPath(); c.arc(x + (seed(id + j) - .5) * 60 * u, y - 14 - u * 44, 1.6 * (1 - u), 0, 7); c.fillStyle = rgba(WARM, (1 - u) * e); c.fill(); }
      }
    },
    /* a photograph of a planet, with fine grains or large ones */
    kv(c, w, h, v, s, k, lit) {
      const cell = 4 + (1 - v) * (1 - v) * 15, steps = 4 + v * 40, R = h * .37, cx = w / 2, cy = h * .49, a = s * .35, L = [Math.cos(a) * .72, -.45, .55 + Math.sin(a) * .25], half = Math.min(w * .43, R * 1.75), nx = Math.ceil(half / cell), ny = Math.ceil(R * 1.12 / cell), cut = soft(k) * (nx * 2 + ny);
      for (let j = -ny; j <= ny; j++) for (let i = -nx; i <= nx; i++) {
        if (i + nx + (j + ny) * .5 > cut) continue; const x = i * cell / R, y = j * cell / R, d = x * x + y * y; let b = 0, col = lit;
        if (d < 1) { const z = Math.sqrt(1 - d), u = Math.atan2(x, z) + s * .16, n = .5 + .5 * Math.sin(y * 11 + Math.sin(u * 3 + y * 4) * 1.3), m = .5 + .5 * Math.sin(u * 5 + y * 7) * Math.sin(u * 2.3 - y * 5); b = Math.max(.05, x * L[0] + y * L[1] + z * L[2]) * (.5 + .32 * n + .3 * m) + .12 * (1 - z) ** 2; col = mix(lit, WHITE, clamp(b * .9 - .15)); }
        const q = y * .94 + x * .3, e = Math.sqrt((x * .955 - y * .3) ** 2 + (q / .24) ** 2), front = d >= 1 || q > 0; if (e > 1.24 && e < 1.68 && front) { const f = .34 + .4 * Math.abs(Math.sin(e * 23)); if (f > b || d >= 1) { b = f; col = mix(WARM, WHITE, .2); } }
        if (b < .04) { if (seed(i * 91 + j * 17) > .994 && d > 1) { b = .5; col = WHITE; } else continue; }
        b = Math.round(b * steps) / steps; if (b <= 0) continue; c.fillStyle = rgba(col, clamp(b)); c.fillRect(cx + i * cell - cell * .44, cy + j * cell - cell * .44, cell * .88, cell * .88);
      }
      const x0 = cx - half - 10, x1 = cx + half + 10, y0 = cy - R * 1.2, y1 = cy + R * 1.2, m = 24; for (const [x, y, sx, sy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) line(c, [[x + sx * m, y], [x, y], [x, y + sy * m]], rgba(lit, .7 * k), 1.6);
    },
    /* counters: everyone waits at one, or goes straight to a free one */
    slots(c, w, h, v, s, k, lit) {
      const n = Math.max(1, Math.round(v)), top = h * .1, high = h * .8, gate = w * .6, slow = 1 + (n - 1) * .13, each = Math.min(high / n, h * .3), y = i => top + high / 2 + (i - (n - 1) / 2) * (n > 1 ? high / n : 0);
      for (let i = 0; i < n; i++) { const Y = y(i), a = each * .4, busy = .5 + .5 * Math.sin(s * 3 / slow + i * 2); glow(c, gate, Y, each * .9, lit, (.14 + .16 * busy) * k); c.beginPath(); c.moveTo(gate - 7, Y + a); c.lineTo(gate - 7, Y - a * .3); c.quadraticCurveTo(gate - 7, Y - a, gate + 5, Y - a); c.quadraticCurveTo(gate + 17, Y - a, gate + 17, Y - a * .3); c.lineTo(gate + 17, Y + a); c.strokeStyle = rgba(mix(lit, WHITE, .3), .9 * k); c.lineWidth = 1.8; c.stroke(); line(c, [[gate + 24, Y], [w * .95, Y]], rgba(lit, .16 * k)); }
      const crowd = 8, period = 1.15 * slow, person = (x, Y, col, a, r) => { glow(c, x, Y, r * 4, col, .4 * a); c.beginPath(); c.arc(x, Y - r * .95, r * .58, 0, 7); c.fillStyle = rgba(mix(col, WHITE, .55), a); c.fill(); c.beginPath(); c.moveTo(x - r * .95, Y + r * 1.1); c.quadraticCurveTo(x - r * .95, Y - r * .2, x, Y - r * .2); c.quadraticCurveTo(x + r * .95, Y - r * .2, x + r * .95, Y + r * 1.1); c.closePath(); c.fill(); }, r = Math.min(13, each * .16 + 5);
      for (let i = 0; i < n; i++) {                  // the line at each counter: the crowd is shared between them
        const mine = Math.max(1, Math.round(crowd / n)), f = (s / period + i * .37) % 1, step = soft(f / .35), Y = y(i); for (let j = 0; j < mine; j++) { const x = gate - 34 - (j + 1 - step) * r * 3.1; if (x > w * .02) person(x, Y + Math.sin(s * 2 + j + i) * 1.2, j ? COLD : lit, k * (j === mine - 1 ? step : 1), r); }
        const out = gate - 34 + soft((f - .05) / .95) * (w * .96 - gate + 34); person(out, Y, WARM, k * (1 - soft((f - .72) / .28)), r); if (f > .25 && f < .6) glow(c, gate + 5, Y, each * .7, WARM, .5 * Math.sin((f - .25) / .35 * Math.PI) * k);
      }
    },
    /* books on a shelf: one with a ribbon opens where it was left, one without is read again from its first page */
    cache_mib(c, w, h, v, s, k, lit) {
      const n = 7, kept = v * n, base = h * .7, bw = w * .088, gap = w * .024, x0 = (w - n * bw - (n - 1) * gap) / 2, turn = s / 3.4, who = [2, 5, 0, 4, 6, 1, 3][Math.floor(turn) % 7], f = turn % 1; line(c, [[w * .05, base], [w * .95, base]], rgba(lit, .5 * k), 1.5); const sh = c.createLinearGradient(0, base, 0, base + h * .16); sh.addColorStop(0, rgba(lit, .13 * k)); sh.addColorStop(1, rgba(lit, 0)); c.fillStyle = sh; c.fillRect(w * .05, base, w * .9, h * .16);
      for (let i = 0; i < n; i++) {
        const has = clamp(kept - i), high = h * (.4 + .1 * seed(i + 2)), x = x0 + i * (bw + gap), lift = i === who ? soft(f / .16) * (1 - soft((f - .86) / .14)) : 0, y = base - lift * h * .1, up = soft(k * 2 - i * .14), top = y - high * up, col = mix(COLD, lit, .35 + .65 * has), g = c.createLinearGradient(x, top, x + bw, y); g.addColorStop(0, rgba(col, .3 + .25 * lift)); g.addColorStop(1, rgba(col, .07)); if (lift) glow(c, x + bw / 2, y - high / 2, high * .9, has > .5 ? lit : COLD, .3 * lift);
        poly(c, [[x, top], [x + bw - 7, top], [x + bw, top + 7], [x + bw, y], [x, y]], g, rgba(mix(col, WHITE, .3), .5 + .4 * lift), 1.2); for (const q of [.12, .17, .84]) line(c, [[x + 4, top + high * q * up], [x + bw - 4, top + high * q * up]], rgba(col, .5 * up), 1);
        if (has > .02) { const rx = x + bw * .62, len = high * (.44 + .06 * Math.sin(s * 1.6 + i)) * has; poly(c, [[rx, top - 5], [rx + 10, top - 5], [rx + 10, top + len], [rx + 5, top + len - 7], [rx, top + len]], rgba(WARM, .95 * has * up)); glow(c, rx + 5, top + len * .5, 24, WARM, .25 * has * up); }
        if (lift > 0) { const read = has > .5 ? 1 : soft((f - .16) / .66), y2 = y - high * .28; line(c, [[x + 8, y2], [x + bw - 8, y2]], rgba(COLD, .4 * lift), 3); if (read > 0) line(c, [[x + 8, y2], [x + 8 + (bw - 16) * read, y2]], rgba(mix(has > .5 ? WARM : lit, WHITE, .4), lift), 3); if (has > .5) { const p = clamp((f - .16) / .3); c.beginPath(); c.arc(x + bw / 2, y - high * .55, 8 + p * 46, 0, 7); c.strokeStyle = rgba(WARM, (1 - p) * lift); c.lineWidth = 1.6; c.stroke(); } }
      }
    },
    /* a picture on the left, an eye on the right: open, it takes the picture in */
    pictures(c, w, h, v, s, k, lit) {
      const px = w * .06, pw = w * .4, py = h * .2, ph = h * .58, ex = w * .765, ey = h * .49, r = Math.min(h * .27, w * .138), scan = s * .26 % 1, seen = v * soft(scan / .7), box = [[px, py], [px + pw - 14, py], [px + pw, py + 14], [px + pw, py + ph], [px + 14, py + ph], [px, py + ph - 14]];
      c.save(); poly(c, box, rgba(lit, .05 * k)); c.clip(); const sun = [px + pw * .7, py + ph * .3], in1 = x => v * clamp((seen * 1.15 - (x - px) / pw) * 9); glow(c, sun[0], sun[1], ph * .5, WARM, (.12 + .5 * in1(sun[0])) * k); c.beginPath(); c.arc(sun[0], sun[1], ph * .1, 0, 7); c.fillStyle = rgba(mix(COLD, mix(WARM, WHITE, .4), in1(sun[0])), (.3 + .7 * in1(sun[0])) * k); c.fill();
      const hill = (b, a, o, z) => { const p = [[px, py + ph]]; for (let i = 0; i <= 26; i++) { const u = i / 26; p.push([px + u * pw, py + ph * (b - a * Math.abs(Math.sin(u * 3.4 + o)) - .04 * Math.sin(u * 17 + o))]); } p.push([px + pw, py + ph]); const g = c.createLinearGradient(px, 0, px + pw, 0); for (const u of [0, .25, .5, .75, 1]) g.addColorStop(u, rgba(mix(COLD, lit, in1(px + u * pw)), (.1 + z * in1(px + u * pw)) * k)); poly(c, p, g, rgba(lit, (.2 + .4 * v) * k)); }; hill(.8, .4, .7, .35); hill(.98, .3, 2.2, .55);
      if (v > .02) { const x = px + seen / Math.max(.01, v) * pw, g = c.createLinearGradient(x - 46, 0, x, 0); g.addColorStop(0, rgba(lit, 0)); g.addColorStop(1, rgba(lit, .4 * v * k)); c.fillStyle = g; c.fillRect(x - 46, py, 46, ph); line(c, [[x, py], [x, py + ph]], rgba(WHITE, .9 * v * k), 1.6); } c.restore(); poly(c, box, null, rgba(lit, .65 * k), 1.4);
      for (let i = 0; i < 46; i++) { const u = (s * .42 + seed(i)) % 1, x0 = px + pw * (.55 + .45 * seed(i + 60)), y0 = py + ph * seed(i + 9), q = soft(u), x = x0 + (ex - x0) * q, y = y0 + (ey - y0) * q - Math.sin(u * Math.PI) * 26 * (seed(i + 30) - .3), col = seed(i + 4) > .7 ? WARM : lit; c.beginPath(); c.arc(x, y, 2.4 * (1 - u * .5), 0, 7); c.fillStyle = rgba(mix(col, WHITE, .4), v * Math.sin(u * Math.PI) * k); c.fill(); }
      const lid = v * (1 - (s % 5.2 > 5 ? Math.sin((s % 5.2 - 5) / .2 * Math.PI) : 0)), W = r * 1.5, hi = r * (.03 + .87 * lid), side = d => { const p = []; for (let i = 0; i <= 40; i++) { const u = i / 20 - 1; p.push([ex + u * W, ey + d * hi * Math.cos(u * Math.PI / 2) ** .8]); } return p; }; c.save(); poly(c, [...side(-1), ...side(1).reverse()], rgba([10, 22, 26], .85 * k)); c.clip(); const look = Math.sin(s * .7) * 5 - 6 * v; glow(c, ex + look, ey, r * 1.1, lit, .6 * v * k);
      for (let i = 0; i < 44; i++) { const a = i / 44 * Math.PI * 2 + s * .05; line(c, [[ex + look + Math.cos(a) * r * .3, ey + Math.sin(a) * r * .3], [ex + look + Math.cos(a) * r * (.62 + .07 * seed(i)), ey + Math.sin(a) * r * (.62 + .07 * seed(i))]], rgba(mix(lit, WHITE, .5 * seed(i + 7)), .75 * k), 1.5); } c.beginPath(); c.arc(ex + look, ey, r * .72, 0, 7); c.strokeStyle = rgba(lit, .9 * k); c.lineWidth = 2; c.stroke(); c.beginPath(); c.arc(ex + look, ey, r * (.25 + .03 * Math.sin(s * 2)), 0, 7); c.globalCompositeOperation = "source-over"; c.fillStyle = "#081014"; c.fill(); c.beginPath(); c.arc(ex + look - r * .16, ey - r * .2, r * .085, 0, 7); c.fillStyle = "#fff"; c.fill(); c.restore();
      line(c, side(-1), rgba(mix(lit, WHITE, .35), k), 2.4); line(c, side(1), rgba(lit, .7 * k), 1.6); for (let i = 1; i < 10; i++) { const u = i / 5 - 1, y = ey - hi * Math.cos(u * Math.PI / 2) ** .8, d = 1 - 2 * (1 - lid); line(c, [[ex + u * W, y], [ex + u * W * 1.1, y - 13 * d]], rgba(lit, .6 * k), 1.6); }
    } };
  function r01(i, n) { return Math.sqrt(i / n); }
})();
