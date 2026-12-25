// 街上情境（12/17 誤報分析後加入）：邊走邊拍、手機晃動時，
//   ① 會撞上的（含斜向、車輛、突然出現）每一次都要在碰撞前警示；② 從旁邊經過的要安靜；③ 人來人往但沒有人會撞到時，誤報要少。
// 這裡抓到過：斜向來人貼著畫面邊緣時混合系統蓋掉純數學的判斷（漏報一半）；兩人交錯、框黏在一起被當成衝過來（誤報）。
//   node tests/street.mjs            約 2～4 分鐘
import { readFileSync } from "node:fs";
import { HazardDetector } from "../js/detector.js";
import { HybridJudge } from "../js/hybrid.js";
import { ByteTracker } from "../js/tracker.js";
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
// 守門考題（v3.6）：每題只有一條規則救得了，拿掉那條就會不及格。規則之間會互相補位，只看一般情境發現不了有人改壞
// need：10 次至少響幾次；lead：提前秒數的中位（沒響算 0）；least：最短提前。只跑這一段：node tests/street.mjs --guards
const GUARDS = [
  { name: "車輛塞滿畫面", s: { kind: "bus", x0: 1.3, z0: 4.8, vx: 0, vz: 0, u: 0.7 }, frame: { camH: 1.1, pitch: 7 }, need: 10, lead: 1.5 },
  { name: "車身擋到路", s: { kind: "bus", x0: 0.9, z0: 7.8, vx: 0, vz: 0, u: 1.2 }, frame: { camH: 1.1 }, need: 10, least: 1.2 },
  { name: "車頂被切到", s: { kind: "bus", x0: 0.5, z0: 4.8, vx: 0, vz: 0, u: 0.7 }, frame: { camH: 1.1 }, need: 10, lead: 2.4 },
  { name: "側邊切到的車（手機偏 8 度）", s: { kind: "truck", x0: 1.2, z0: 6.1, vx: 0, vz: 0, u: 1.1 }, frame: { camH: 1.3, yaw: 8 }, need: 5 },
  { name: "行人塞滿畫面", s: { kind: "walker", x0: 0.6, z0: 1, vx: -0.9, vz: -0.5, u: 0 }, frame: { camH: 1.3, pitch: -5 }, need: 10, lead: 0.31 },
];
for (const { name, s, frame, need, lead = 0, least = 0 } of GUARDS) {
  const keep = { camH: FRAME.camH, pitch: FRAME.pitch, yaw: FRAME.yaw }, L = [];
  Object.assign(FRAME, frame);
  for (const fps of [8, 10]) for (const seed of [1, 2, 3, 4, 5]) { const r = await runOnce({ name, ...s }, fps, seed * 1000 + 7); L.push(r.first.NOTICE != null && r.first.NOTICE < r.tc ? r.tc - r.first.NOTICE : 0); }
  Object.assign(FRAME, keep);
  L.sort((a, b) => a - b);
  const hit = L.filter(v => v > 0).length, mid = (L[4] + L[5]) / 2, ok = hit >= need && mid >= lead && L[0] >= least;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 守門 ${name}：響 ${hit}/10（至少 ${need}），提前中位 ${mid.toFixed(2)}（至少 ${lead}）、最短 ${L[0].toFixed(2)}（至少 ${least}）`);
}
// 走近後停住：站在停著的車旁邊、跟人面對面講話，不能一直響（停住 4 秒後的 16 秒裡，平均響幾秒）
for (const [name, kind, d, limit] of [["站在停著的車旁邊 0.8 m", "car", 0.8, 8], ["跟人面對面 0.65 m", "walker", 0.65, 3.5]]) {
  let on = 0, n = 0;
  for (const x of [0, 0.15, 0.3]) for (const seed of [1, 2, 3]) {
    const s = { name, kind, x0: x, z0: 4, vx: 0, vz: 0, u: 0, sec: 4 - d + 20, path: t => [x, Math.max(d, 4 - t)] }, engine = new AlertEngine(); n++;
    await runOnce(s, 10, seed * 991, (t, tracks) => { if (engine.update(tracks, t, false, { frameWidth: FRAME.w }).beep && t > 4 - d + 4) on += 0.1; });
  }
  if (on / n > limit) bad++;
  console.log(`${on / n <= limit ? "✓" : "✗"} ${name}：16 秒裡平均響 ${(on / n).toFixed(1)} 秒（上限 ${limit}）`);
}
// 影子（v3.7，12/18 傍晚實拍）：使用者自己的影子越走越長，框一邊變寬一邊往上長；真的矮小的人靠近時頭只會往下移。同樣變寬，只差頭往哪邊走
{
  const J = new HybridJudge(spec), rows = up => Array.from({ length: 16 }, (_, k) => ({ t: k / 10, x1: 240 - 50 - 3 * k, x2: 240 + 50 + 3 * k, y1: 500 + (up ? -4 : 2) * k, y2: H - 1, ox: 0, oy: 0, predicted: false }));
  const shadow = J.lowAhead(rows(true), W, H, H / 2, [0, 0]), child = J.lowAhead(rows(false), W, H, H / 2, [0, 0]), ok = shadow == null && child != null;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 自己的影子不響、矮小的人要響：影子 ${shadow}，矮小的人 ${child?.toFixed(1)} 秒`);
}
// 路邊停車在旁邊時安靜，但使用者轉身朝它走就不能再安靜（v3.7）。同一台車、輪子已在畫面外，只差有沒有轉身
{
  const quiet = turn => { const J = new HybridJudge(spec); let r;
    for (let k = 0; k < 16; k++) { const near = k >= 10, off = turn && near ? -(k - 9) * 45 : 0, x1 = 350 + 3 * Math.min(k, 9) + off, b = { x1, y1: 250 - 4 * k, x2: W - 1, y2: near ? H - 1 : 500 + 10 * k, ox: off, oy: 0, predicted: false };
      r = J.sidePass(1, b, W, H, 1.5, off, k / 10, 2.5, 1.3, H / 2, HybridJudge.LENGTH_M.car); }
    return r; };
  const ok = quiet(false) && !quiet(true);
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 路邊停車：直直走過 ${quiet(false) ? "安靜" : "不安靜"}、轉身朝它走 ${quiet(true) ? "還是安靜（危險）" : "恢復判斷"}`);
}
// 只露半個身子的人走回畫面、框變高不算衝過來；整個人看得到之後真的變近，照樣要響（v3.8，實拍 IMG_5905）
{
  const back = grow => { const J = new HybridJudge(spec); return J.regrown(Array.from({ length: 9 }, (_, k) => { const cut = k < 5, h = cut ? 200 : 300 * grow ** (k - 5);
    return { t: k / 10, x1: cut ? 0 : 10, x2: 90, y1: 220, y2: 220 + h, ox: 0, oy: 0, predicted: false, fix: { full: true, soft: false, cut: [0, cut ? 1 : 0] } }; })); };
  const ok = back(1) && !back(1.06);
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 走回畫面的人 ${back(1) ? "安靜" : "誤響"}、真的變近 ${back(1.06) ? "沒響（危險）" : "照樣響"}`);
}
// v3.8：從右邊走進來、頭腳都被切掉的人（量不到身高）：走到面前要響；停在旁邊、2.5 m 外橫越（看起來窄）要安靜
{
  const spec = JSON.parse(readFileSync(new URL("../models/hybrid-model.json", import.meta.url), "utf8")), W = 480, Hf = 640;
  const walk = (from, to, w) => { const J = new HybridJudge(spec); J.sideAt.set(1, 0); return J.enteringByWidth(1, Array.from({ length: 6 }, (_, k) => { const c = from + (to - from) * k / 5;
    return { t: k / 10, x1: c - w / 2, x2: c + w / 2, y1: 0, y2: Hf - 1, ox: 0, oy: 0, predicted: false }; }), W, Hf, 545, 0); };
  const got = [walk(370, 260, 210), walk(365, 362, 210), walk(420, 260, 100)], ok = String(got) === "true,false,false";
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 用身寬判斷走進面前：走到面前、停在旁邊、遠處橫越 → ${got}（應為 true,false,false）`);
}
// 車有長度（v3.7）：以前模擬的車是紙板，考不出「走過路邊停車一直響」（實拍 IMG_5745）。經過的要安靜，車身真的擋到路的照樣要響
FRAME.depth = true;
for (const [name, kind, x0, hit] of [["走過路邊停車 2.2 m（車有長度）", "car", 2.2, false], ["走過路邊停車 −2.4 m（車有長度）", "car", -2.4, false], ["停著的車偏 0.8 m（車有長度，會撞到）", "car", 0.8, true], ["停著的貨車偏 −0.9 m（車有長度，會撞到）", "truck", -0.9, true]]) {
  let n = 0;
  for (const fps of [8, 10]) for (const seed of [1, 2, 3, 4, 5]) { const r = await runOnce({ name, kind, x0, z0: 12, vx: 0, vz: 0, u: 1.1, sec: 10.7 }, fps, seed * 1000 + fps); n += r.first.NOTICE != null && r.first.NOTICE < (r.tc ?? 10.4); }
  const ok = hit ? n === 10 : n <= 2;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} ${name}：響 ${n}/10（${hit ? "至少 10" : "最多 2"}）`);
}
FRAME.depth = false;
// 突然塞到面前（v3.9，12-22 實拍）：第二幀就要響，追蹤每幀換編號也要響；一直走在前面 1 m 的人只是換了編號，不能當成突然出現
{
  const box = k => [230 - 45 * k, 60, 430 - 45 * k, H - 1], at = (J, id, b, t) => [...J.update([{ trackId: id, rawLabel: "person", box: b }], t, W, H, 1.3).values()][0];
  const pops = same => { const J = new HybridJudge(spec); at(J, 1, box(0), 0); return at(J, same ? 1 : 2, box(1), 0.1).confirmed; };
  const J = new HybridJudge(spec), ahead = [140, 60, 340, H - 1]; let swapped = false;
  for (let k = 0; k < 40; k++) { const r = at(J, k < 30 ? 1 : 2, ahead, k / 10); if (k >= 30) swapped ||= r.gate === "突然出現"; }
  const ok = pops(true) && pops(false) && !swapped;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 突然塞到面前：同編號 ${pops(true) ? "響" : "沒響"}、換編號 ${pops(false) ? "響" : "沒響"}、前面的人換編號 ${swapped ? "誤認" : "沒誤認"}`);
}
// v3.10：頭頂偏低但身體很寬的人也算在面前；窄的（遠的）不算。大框的人信心普通也第一次就算數，小框照舊要等
{
  const low = (w, top = 200) => { const J = new HybridJudge(spec); let r; for (const t of [0, 0.1]) r = [...J.update([{ trackId: 1, rawLabel: "person", box: [240 - w / 2, top, 240 + w / 2, H - 1] }], t, W, H, 1.3).values()][0]; return r.gate === "突然出現"; };
  const first = near => new ByteTracker().update([{ box: [140, 60, 340, 639], score: 0.5, rawLabel: "person", near }], 0, { vx: 0, vy: 0 }).length;
  const got = [low(200), low(100), low(200, 450), first(true), first(false)], ok = String(got) === "true,false,false,1,0";
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 頭頂偏低的近人、遠人、自己的影子、大框第一次、小框第一次 → ${got}（應為 true,false,false,1,0）`);
}
// v3.11：前一個人走掉 1 秒後，同一個位置又冒出第二個人（新編號或沿用舊編號），第二幀就要響
{
  const second = id => {
    const J = new HybridJudge(spec), box = [140, 60, 340, H - 1]; let r;
    for (let k = 0; k < 10; k++) J.update([{ trackId: 1, rawLabel: "person", box }], k / 10, W, H, 1.3);
    for (let k = 10; k < 19; k++) J.update([{ trackId: 1, rawLabel: "person", box, isPredicted: true }], k / 10, W, H, 1.3);
    for (const t of [1.9, 2.0]) r = J.update([{ trackId: id, rawLabel: "person", box }], t, W, H, 1.3).get(id);
    return r.gate === "突然出現" && r.confirmed;
  };
  const got = [second(2), second(1)], ok = got.every(Boolean);
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 走掉 1 秒後又冒出第二個人：新編號、沿用舊編號 → ${got}（應為 true,true）`);
}
// v3.12：跟在別人後面 1 公尺，他被擋住 1 秒再出現（同編號或新編號、偏 10 公分）不響
{
  const again = id => {
    const J = new HybridJudge(spec); let hit = false;
    for (let k = 0; k < 60; k++) {
      const gone = k >= 30 && k < 40, dx = k < 40 ? 0 : 50, box = [110 + dx, 100, 370 + dx, H - 1];
      const r = J.update([{ trackId: k < 40 ? 1 : id, rawLabel: "person", box, isPredicted: gone }], k / 10, W, H, 1.3).get(k < 40 ? 1 : id);
      if (k >= 40 && r.confirmed) hit = true;
    }
    return hit;
  };
  const got = [again(1), again(2)], ok = !got.some(Boolean);
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 前面的人被擋住 1 秒再出現：同編號、新編號 → ${got}（應為 false,false）`);
}
// v3.10：一直走在前面的人不響；別人從左邊切進來、接手同一個編號，塞滿畫面要在 0.4 秒內響
{
  const J = new HybridJudge(spec); let quiet = true, first = null;
  for (let k = 0; k < 40; k++) {
    const cut = k >= 30, box = cut ? [0, 0, 200 + 25 * (k - 30), H - 3] : [180, 90, 330, 600];
    const r = [...J.update([{ trackId: 1, rawLabel: "person", box }], k / 10, W, H, 1.3).values()][0];
    if (r?.confirmed) { if (cut) first ??= k - 30; else quiet = false; }
  }
  const ok = quiet && first != null && first <= 4;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 從旁邊切進來、接手編號：前面的人 ${quiet ? "安靜" : "誤響"}，切進來後 ${first == null ? "沒響" : (first / 10).toFixed(1) + " 秒響"}（最多 0.4）`);
}
if (process.argv.includes("--guards")) process.exit(bad ? 1 : 0);
for (const s of [...SCENARIOS, ...HELD_OUT, ...VEHICLES]) {
  let alerts = 0, runs = 0, tc = null; const lead = [];
  for (const fps of [6, 10]) for (const seed of [1, 2, 3, 4, 5]) {
    const r = await runOnce(s, fps, seed * 1000 + fps);
    tc = r.tc; runs++;
    if (r.first.NOTICE != null && (tc == null || r.first.NOTICE < tc)) { alerts++; if (tc != null) lead.push(tc - r.first.NOTICE); }
  }
  // v3.6：在前方 2.5 m 橫越、同時正在接近的人，AI 偶爾會提醒（120 次中 2 次，v3.5 是 0）。這是換取突然出現少漏報的代價，容許 10 次 1 次
  const ok = tc != null ? alerts === runs : alerts <= (s.name === "前方 2 m 先橫越過去" ? 1 : 0);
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
