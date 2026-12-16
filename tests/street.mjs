// 街上情境（12/17 誤報分析後加入）：邊走邊拍、手機晃動時，
//   ① 會撞上的（含斜向、車輛、突然出現）每一次都要在碰撞前警示；② 從旁邊經過的要安靜；③ 人來人往但沒有人會撞到時，誤報要少。
// 這裡抓到過：斜向來人貼著畫面邊緣時混合系統蓋掉純數學的判斷（漏報一半）；兩人交錯、框黏在一起被當成衝過來（誤報）。
//   node tests/street.mjs            約 2～4 分鐘
import { readFileSync } from "node:fs";
import { HazardDetector } from "../js/detector.js";
import { AlertEngine } from "../js/alerts.js";
import { C } from "../js/config.js";
import { focalPx } from "../js/analysis.js";
import { FRAME, HELD_OUT, SCENARIOS, VEHICLES, runOnce } from "./sim.js";

const spec = JSON.parse(readFileSync(new URL("../models/hybrid-model.json", import.meta.url), "utf8"));
const W = 480, H = 640, F = focalPx(W, H), cam = C.CAMERA_HEIGHT_CM / 100;
const rng = s => () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const data = new Uint8ClampedArray(W * H * 4).map((_, i) => i % 4 === 3 ? 255 : ((i >> 2) * 7919) % 255);
// 一條人行道 60 秒：我以 1.1 m/s 走；人流全部從旁邊 ≥ 0.8 m 經過（相對路線的最近距離），沒有人會撞到
async function street(seed, h, { fps = 10, perMin = 25, merge = .1, sec = 60 } = {}) {
  const r = rng(seed), g = () => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()), P = [];
  for (let i = 0; i < perMin * sec / 60; i++) { const k = r(), side = r() < .5 ? -1 : 1, x = side * (.8 + 1.7 * r()), t0 = r() * sec, H0 = 1.55 + .3 * r();
    P.push(k < .65 ? { kind: "對向", x, drift: side * .05 * r(), z0: 14, v: -(1.0 + .5 * r()), t0, H0 } : k < .85 ? { kind: "站著", x, drift: 0, z0: 12, v: 0, t0, H0 } : { kind: "同向慢走", x, drift: 0, z0: 8, v: .6 + .2 * r(), t0, H0 }); }
  const yolo = { next: [], backend: "sim", detect() { return Promise.resolve(this.next); }, buildMask: ({ box: [a, b, c, e] }) => ({ data: new Uint8Array(1).fill(1), gw: 1, gh: 1, x: a, y: b, cell: 1, area: (c - a) * (e - b) * .6 }) };
  const D = new HazardDetector(yolo, null); D.useHybrid(h); D.tiltOk = true; const E = new AlertEngine(0), rad = Math.PI / 180, w = 2 * Math.PI * 1.8, sh = t => [F * 3 * rad * Math.sin(w / 2 * t), F * 2.5 * rad * Math.sin(w * t)];
  const ev = []; let on = false, offAt = -9, onT = 0, n = 0, mg = new Map();
  for (let t = 0; t < sec; t += 1 / fps) { const [dx, dy] = sh(t), B = [];
    for (const p of P) { const a = t - p.t0; if (a < 0) continue; const z = p.z0 + (p.v - 1.1) * a, x = p.x + p.drift * a; if (z < .4 || z > 15) continue;
      const hh = F * p.H0 / z, cx = W / 2 + F * x / z + dx, half = F * .25 / z, e = .5 + .0147 * hh, y2 = H / 2 + F * cam / z + dy; let b = [cx - half + e * g(), y2 - hh + e * g(), cx + half + e * g(), y2 + (.5 + .024 * hh) * g()];
      b = [Math.max(0, b[0]), Math.max(0, b[1]), Math.min(W - 1, b[2]), Math.min(H - 1, b[3])].map(Math.round); if (b[2] - b[0] < 4 || b[3] - b[1] < 8 || r() < .01) continue; B.push({ b, z, p }); }
    B.sort((a, b) => a.z - b.z); const out = [];
    for (const q of B) { const c = out.find(o => { const iw = Math.min(o.b[2], q.b[2]) - Math.max(o.b[0], q.b[0]); return iw > 0 && iw / (q.b[2] - q.b[0]) > .3; });
      if (!c) { out.push({ ...q, b: [...q.b] }); continue; } const iw = (Math.min(c.b[2], q.b[2]) - Math.max(c.b[0], q.b[0])) / (q.b[2] - q.b[0]); if (iw > .7) continue;      // 被擋住七成以上：偵測不到
      if (r() < merge) c.b = [Math.min(c.b[0], q.b[0]), Math.min(c.b[1], q.b[1]), Math.max(c.b[2], q.b[2]), Math.max(c.b[3], q.b[3])]; else out.push({ ...q, b: [...q.b] }); }
    yolo.next = out.map(o => ({ box: o.b, score: .9, rawLabel: "person" })); const [ax, ay] = sh(t - 1 / fps);
    const tr = await D.process({ canvas: null, imageData: { data }, width: W, height: H }, t, [(dx - ax) * fps / F + .01 * g(), (dy - ay) * fps / F + .01 * g()]), o = E.update(tr, t, false, { frameWidth: W }), z = tr.filter(x => x.inCollisionZone && x.ttcSec <= 3); n += o.speech.length;
    if (z.length) { onT += 1 / fps; if (!on && t - offAt > 1) { const q = z[0], m = out.map(o => [Math.abs(o.b[0] - q.box[0]) + Math.abs(o.b[2] - q.box[2]), o]).sort((a, b) => a[0] - b[0])[0]?.[1]; ev.push({ gate: String(q.hybrid?.gate), kind: m?.p.kind, x: m && Math.abs(m.p.x), z: m?.z, ttc: q.ttcSec }); } on = true; offAt = t; } else on = false; }
  return { ev, n, onT }; }

let bad = 0;
FRAME.hybrid = spec;
for (const s of [...SCENARIOS, ...HELD_OUT, ...VEHICLES]) {
  let alerts = 0, runs = 0, tc = null; const lead = [];
  for (const fps of [6, 10]) for (const seed of [1, 2, 3, 4, 5]) {
    const r = await runOnce(s, fps, seed * 1000 + fps);
    tc = r.tc; runs++;
    if (r.first.NOTICE != null && (tc == null || r.first.NOTICE < tc)) { alerts++; if (tc != null) lead.push(tc - r.first.NOTICE); }
  }
  const ok = tc != null ? alerts === runs : alerts === 0;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} ${tc != null ? "會撞" : "不會"} ${s.name}：${alerts}/${runs} 次警示${lead.length ? `，最短提前 ${Math.min(...lead).toFixed(1)} 秒` : ""}`);
}
for (const [name, opt, limit] of [["一般人流（每分鐘 25 人）", {}, 0.6], ["擁擠（每分鐘 60 人）", { perMin: 60 }, 1.5]]) {
  let n = 0;
  for (let seed = 1; seed <= 8; seed++) n += (await street(seed, spec, opt)).ev.length;
  const ok = n / 8 <= limit;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} ${name}，沒有人會撞到：每分鐘誤報 ${(n / 8).toFixed(1)} 次（上限 ${limit}）`);
}
process.exit(bad ? 1 : 0);
