// 一致性測試：同一批影片的原始框，JS（js/hybrid.js）與離線驗證的 Python（hybrid_system.py）每一幀的結果要相同。
// 測試資料 tests/hybrid-fixtures.json 由 AI碰撞模型_市賽/程式/export_model.py 產生（Python 的逐幀答案）。
//   node tests/hybrid-parity.mjs
import { readFileSync } from "node:fs";
import { HybridJudge } from "../js/hybrid.js";

const spec = JSON.parse(readFileSync(new URL("../models/hybrid-model.json", import.meta.url), "utf8"));
const fixtures = JSON.parse(readFileSync(new URL("./hybrid-fixtures.json", import.meta.url), "utf8"));
HybridJudge.BY_WIDTH = HybridJudge.REGROWN = HybridJudge.POP_IN = false;       // v3.8、v3.9 這三條只有手機版有，Python 沒有；它們自己的測試在 street.mjs --guards
const TOL = 1e-6;
let frames = 0, bad = 0, edge = 0;
const close = (a, b) => (a == null || b == null ? a == b : Math.abs(a - b) <= TOL * Math.max(1, Math.abs(b)));

for (const fx of fixtures) {
  const judge = new HybridJudge(spec);
  // 依時間把所有軌跡的框排好，逐幀餵給 JS（與手機上的偵測器一樣，一幀一次）
  const byTime = new Map();
  for (const [tid, rows] of Object.entries(fx.tracks)) {
    for (const [t, x1, y1, x2, y2, predicted, label] of rows) {
      if (!byTime.has(t)) byTime.set(t, []);
      byTime.get(t).push({ trackId: Number(tid), rawLabel: label, box: [x1, y1, x2, y2], isPredicted: !!predicted });
    }
  }
  const expected = new Map(fx.frames.map(fr => [`${fr.tid}@${fr.t}`, fr]));
  let firstAlert = null, matched = 0;
  for (const t of [...byTime.keys()].sort((a, b) => a - b)) {
    const out = judge.update(byTime.get(t), t, fx.W, fx.Hf, fx.cam, 0);
    for (const [tid, j] of out) {
      if (j.confirmedNow && (firstAlert == null || t < firstAlert)) firstAlert = t;
      const e = expected.get(`${tid}@${t}`);
      if (!e) {
        if (j.p != null) { bad++; console.log(`✗ ${fx.clip} 軌跡${tid} t=${t}：JS 有樣本、Python 沒有`); }
        continue;
      }
      matched++;
      frames++;
      const diffs = [];
      if (!j.raw || j.raw.some((v, i) => !close(v, e.raw[i]))) diffs.push(`模型輸入（第 ${j.raw?.findIndex((v, i) => !close(v, e.raw[i]))} 個）JS ${j.raw?.slice(40)} Py ${e.raw.slice(40)}`);
      if (!j.mf || j.mf.some((v, i) => !close(v, e.mf[i]))) diffs.push(`數學特徵 JS ${j.mf?.map(v => v.toFixed(4))} Py ${e.mf.map(v => v.toFixed(4))}`);
      if (!close(j.r, e.r)) diffs.push(`r JS ${j.r} Py ${e.r}`);
      if ((j.recent == null) !== (e.recent == null) || j.recent?.some((v, i) => !close(v, e.recent[i]))) diffs.push(`近 0.5 秒走向 JS ${j.recent} Py ${e.recent}`);
      // 數值剛好落在決策樹分界上時，兩邊最後一位小數的差異會走到不同分支。
      // 同一組輸入兩邊機率相同＝模型一致，只計數；判斷結果（hit、urgent）不同仍算失敗
      if (!close(j.p, e.p) && close(judge.predict(e.raw), e.p)) edge++;
      else if (!close(j.p, e.p)) diffs.push(`p JS ${j.p} Py ${e.p}`);
      for (const k of ["young", "hit", "urgent"]) if (j[k] !== e[k]) diffs.push(`${k} JS ${j[k]} Py ${e[k]}`);
      if (diffs.length) { bad++; if (bad <= 20) console.log(`✗ ${fx.clip} 軌跡${tid} t=${t}：${diffs.join("；")}`); }
    }
  }
  if (matched !== fx.frames.length) { bad++; console.log(`✗ ${fx.clip}：Python ${fx.frames.length} 幀，JS 只對到 ${matched} 幀`); }
  const sameAlert = firstAlert == null ? fx.firstAlert == null : fx.firstAlert != null && Math.abs(firstAlert - fx.firstAlert) < 1e-9;
  if (!sameAlert) bad++;
  console.log(`${sameAlert ? "✓" : "✗"} ${fx.clip}：${matched} 幀；第一次警示 JS ${firstAlert} ／ Python ${fx.firstAlert}`);
}
// 晃動補償：人站著走近、鏡頭左右轉動（畫面整個平移）。給了鏡頭位移後，AI 看到的框序列與數學特徵要跟鏡頭不動時相同
{
  const run = (pan, comp) => {
    const judge = new HybridJudge(spec);
    let last = null;
    for (let i = 0; i < 30; i++) {
      const t = i / 15, Z = 6 - 1.2 * t, h = 545 * 1.7 / Z, off = pan ? 40 * Math.sin(3 * t) : 0;   // 鏡頭左右晃 ±40 像素
      const cx = 180 + off;                                     // 偵測框跟著畫面一起移動
      const out = judge.update([{ trackId: 1, rawLabel: "person", box: [cx - h / 6, 320 - h / 2, cx + h / 6, 320 + h / 2], isPredicted: false }],
                               t, 360, 640, 1.35, 0, comp ? { offsetX: off, offsetY: 0 } : null);
      if (out.get(1).raw) last = out.get(1);
    }
    return last;
  };
  const still = run(false, false), shaky = run(true, true), noComp = run(true, false);
  const dLand = Math.abs(still.mf[1] - shaky.mf[1]);
  const ok = dLand < 1e-6 && Math.abs(still.p - shaky.p) < 0.05;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 晃動補償：鏡頭晃 ±40 px｜落點 不晃 ${still.mf[1].toFixed(2)} m、晃＋補償 ${shaky.mf[1].toFixed(2)} m、`
    + `晃沒補償 ${noComp.mf[1].toFixed(2)} m｜AI 機率 ${still.p.toFixed(2)}／${shaky.p.toFixed(2)}／${noComp.p.toFixed(2)}`);
}
// 換手機（v3.2，v3.6 改用 60 條路線）：同一個人走來，用廣角（視角大 25%）、標準、長焦手機看，系統不知道換了手機（焦距一律當 545）。
// 40 個比例和鏡頭無關；剩下的差異來自本來就要焦距才算得準的 4 個距離數字。
// 以前只看一條路線的最大差距，落在哪裡很看運氣（v3.5 是 0.26，換成 60 條路線後最大 0.58），所以改看 95% 的差距與警示有沒有跟著變。
// 只比兩支手機都完整看到人的幀：長焦視角窄，人比較早被切到，那是鏡頭的限制，不是判斷不一致。
// 分兩種：不知道焦距（只鎖住不要更差）；自動量到焦距（AUTO_FOCAL，含 5% 誤差）後，AI 機率要幾乎相同
for (const [name, known, limit, limitFlips] of [["不知道焦距", false, 0.20, 12], ["量到焦距（誤差 5%）", true, 0.02, 12]]) {
  const frac = x => x - Math.floor(x), gaps = []; let flips = 0, n = 0;
  for (let k = 0; k < 60; k++) {
    const r = (a, b, i) => a + (b - a) * frac(Math.sin(k * 12.9898 + i * 78.233) * 43758.5453);
    const x0 = r(-2.5, 2.5, 1), x1 = r(-1.2, 1.2, 2), z0 = r(5, 9, 3), v = r(0.8, 2, 4), H = r(1.5, 1.85, 5);
    const run = z => {
      const judge = new HybridJudge(spec), ps = new Map(), f = 545 * z; let first = null, cut = false;
      if (known) judge.setFocal(f * 1.05);
      for (let i = 0; i / 12 < z0 / v - 0.4; i++) {
        const t = i / 12, Z = z0 - v * t, h = f * H / Z, cx = 180 + f * (x0 + (x1 - x0) * t * v / z0) / Z, foot = 320 + f * 1.3 / Z;
        const box = [Math.max(0, cx - 0.16 * h), Math.max(0, foot - h), Math.min(359, cx + 0.16 * h), Math.min(639, foot)];
        cut ||= box[0] <= 2 || box[2] >= 357 || box[1] <= 2 || box[3] >= 637;
        if (box[2] - box[0] < 8) continue;
        const j = judge.update([{ trackId: 1, rawLabel: "person", box, isPredicted: false }], t, 360, 640, 1.3, 0).get(1);
        if (j.p != null && !cut) ps.set(i, j.p);
        if (j.confirmed) first ??= t;
      }
      return { ps, first };
    };
    const base = run(1);
    for (const z of [0.8, 1.25]) {
      const o = run(z);
      for (const [i, p] of base.ps) if (o.ps.has(i)) gaps.push(Math.abs(p - o.ps.get(i)));
      n++;
      if ((base.first == null) !== (o.first == null) || Math.abs((base.first ?? 0) - (o.first ?? 0)) > 0.3) flips++;
    }
  }
  gaps.sort((a, b) => a - b);
  const p95 = gaps[Math.floor(gaps.length * 0.95)], ok = p95 <= limit && flips <= limitFlips;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 換手機，${name}：60 條路線 × 廣角、長焦，AI 機率差 95% 在 ${p95.toFixed(2)} 內（上限 ${limit}）、最大 ${gaps[gaps.length - 1].toFixed(2)}；警示因此改變 ${flips}/${n}（上限 ${limitFlips}）`);
}
// 解除（v2.6）：走近到 1.8 m 停下不動 → 停下後 1 秒內要解除；走近途中要有警示
{
  const judge = new HybridJudge(spec), states = [];
  for (let i = 0; i < 90; i++) {
    const t = i / 15, Z = Math.max(1.8, 6 - 1.2 * t), h = 545 * 1.7 / Z, foot = 320 + 545 * 1.35 / Z;   // 3.5 秒時停下
    const out = judge.update([{ trackId: 1, rawLabel: "person", box: [180 - h / 6, foot - h, 180 + h / 6, Math.min(foot, 640)], isPredicted: false }], t, 360, 640, 1.35, 0);
    states.push([t, out.get(1).confirmed]);
  }
  const ok = states.some(([t, c]) => t < 3.5 && c) && states.every(([t, c]) => t < 4.5 || !c);
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 站著不動解除：警示到 ${Math.max(...states.filter(s => s[1]).map(s => s[0])).toFixed(2)} 秒（3.50 秒停下）`);
}
// 警示分級：數學算得出 TTC 照 TTC（> 3 秒最多「注意」）；算不出來才用 AI 機率（≥0.85 停、≥0.60 危險、其餘注意）
{
  const judge = new HybridJudge(spec);
  const cases = [[{ p: 0.9, ttc: 3.8 }, 3.0], [{ p: 0.9, ttc: 2.1 }, 2.1], [{ p: 0.9, ttc: null }, 1.8], [{ p: 0.7, ttc: null }, 2.4], [{ p: 0.4, ttc: null }, 3.0]];
  let ok = true;
  for (const [j, want] of cases) {
    judge.update = () => new Map([[1, { ...j, hit: true, gate: "測試", confirmed: true }]]);
    const r = judge.apply([{ trackId: 1, rawLabel: "person", box: [0, 0, 1, 1], ttcSec: Infinity }], 0, 360, 640, 1.35)[0];
    if (Math.abs(r.ttcSec - want) > 1e-9) { ok = false; console.log(`  ✗ p=${j.p} TTC=${j.ttc} → ${r.ttcSec}（應為 ${want}）`); }
  }
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 警示分級：5 種情況`);
}
// 貼邊經過（v3.3）：框只貼右邊、上下完整、AI 沒有樣本時——
// 路邊停的車（內側邊緣離中線 ≥ 0.6 m、不動）不響；內側邊緣在路中間、或很快往內移的仍照數學響
{
  const run = (frames, ttc = 1.5) => {
    const judge = new HybridJudge(spec); let r;
    frames.forEach(([x1, h], i) => {
      r = { trackId: 1, rawLabel: "car", box: [x1, 320 - h / 2, 360, 320 + h / 2], ttcSec: ttc, inCollisionZone: true };
      judge.apply([r], i * 0.1, 360, 640, 1.35);
    });
    return r.inCollisionZone;
  };
  const parked = Array.from({ length: 8 }, (_, i) => [180 + 0.5 * (100 + 20 * i), 100 + 20 * i]);   // 內側 0.5 個框高＝0.75 m，不動
  const centre = Array.from({ length: 8 }, (_, i) => [180 + 0.1 * (100 + 20 * i), 100 + 20 * i]);   // 內側 0.15 m：在路上
  const cutIn = Array.from({ length: 8 }, (_, i) => [180 + (0.9 - 0.15 * i) * 200, 200]);            // 每秒往內 1.5 框高：切進來
  const got = [run(parked), run(centre), run(cutIn)], ok = got[0] === false && got[1] === true && got[2] === true;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 貼邊經過：路邊停車 ${got[0] ? "響" : "不響"}、在路中間 ${got[1] ? "響" : "不響"}、往內切進來 ${got[2] ? "響" : "不響"}`);
}
// 補框（v3.4）：先看過完整的人，之後頭頂、側邊、頭腳都被切到，補回來的框高、中心要接近真的；車和整個在畫面外的不補
{
  const judge = new HybridJudge(spec), H0 = 1.62, cam = 1.2, F = 545, pitch = -60;       // 地平線在中線上方 60 px（手機朝下）
  const full = Z => { const hz = 320 + pitch, h = F * H0 / Z; return { h, y1: hz - F * (H0 - cam) / Z, y2: hz + F * cam / Z }; };
  const see = (t, Z, cx, label = "person", dy = 0) => { const b = full(Z), w = b.h * 0.31;
    const p = { t, x1: Math.max(0, cx - w / 2), y1: Math.max(0, b.y1 + dy), x2: Math.min(359, cx + w / 2), y2: Math.min(639, b.y2 + dy), ox: 0, oy: dy, predicted: false };
    return { b, p, fix: judge.repair(1, p, label, 360, 640, 1.7, 1.35, 320) }; };
  for (let i = 0; i < 20; i++) { const { b } = see(i / 10, 6 - 0.17 * i, 180); judge.tops.set(1, [...(judge.tops.get(1) ?? []), { t: i / 10, h: b.h, y: b.y1, w: b.h * 0.31 }]); }
  const err = [["頭切腳在", see(2.1, 2.2, 180, "person", -200)], ["頭腳都切", see(2.2, 1.2, 180, "person", -100)], ["右邊切", see(2.3, 3, 340)]]
    .map(([n, { b, p, fix }]) => [n, fix ? Math.max(Math.abs((fix.y2 - fix.y1) / b.h - 1), n === "右邊切" ? Math.abs((fix.x1 + fix.x2) / 2 - 340) / b.h : 0) : 1, fix?.cut.join("")]);
  const none = see(2.4, 3, 340, "car").fix === null && judge.repair(1, { t: 3, x1: -80, y1: 100, x2: -5, y2: 400, oy: 0 }, "person", 360, 640, 1.7, 1.35, 320) === null;
  // 錯身的人走到畫面邊：TTC 很短、落點 1.0 m，AI 只有七成把握不能推翻；落點在路徑內照樣響
  const side = judge.frameDecision(0.7, [1 / 1.1, 1.0, 1.0, 0.3, 0.9, 0.8], 0.5, false, null, true)[0], inPath = judge.frameDecision(0, [1 / 1.1, 0.3, 0.3, 0.1, 0.3, 0.8], 0.5, false, null, true)[0];
  const ok = err.every(([, e, c]) => e < 0.05) && err.map(e => e[2]).join() === "10,10,01" && none && !side && inPath;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 補框：${err.map(([n, e]) => `${n} 差 ${(e * 100).toFixed(1)}%`).join("、")}；車不補 ${none ? "對" : "錯"}；錯身到畫面邊 ${side ? "響" : "不響"}、在路徑內 ${inPath ? "響" : "不響"}`);
}
// 走進畫面（v3.5）：人從左邊走進來時框突然變大，偵測器會說「換了人」（trackRestarted）——歷史要留著；
// 一直在畫面中間的人突然變大（兩人交錯）才清掉。很近的人第一幀就有 AI 機率，遠的照舊等 3 幀
{
  const see = (judge, t, box, extra = {}) => judge.update([{ trackId: 1, rawLabel: "person", box, ...extra }], t, 360, 640, 1.35).get(1);
  const run = first => { const judge = new HybridJudge(spec); first.forEach((b, i) => see(judge, i * 0.1, b)); see(judge, 0.3, [28, 66, 146, 640], { trackRestarted: true, badSample: false }); return judge.hist.get(1).length; };
  const entering = run([[0, 208, 73, 607], [0, 182, 74, 613], [2, 118, 87, 611]]), swapped = run([[150, 208, 223, 607], [150, 182, 224, 613], [150, 180, 225, 611]]);
  const near = see(new HybridJudge(spec), 0, [100, 100, 220, 560]).p, far = see(new HybridJudge(spec), 0, [160, 250, 190, 350]).p;
  const away = new HybridJudge(spec).frameDecision(0.3, [1 / 1.4, 2.2, 2.0, 0.5, 0.5, 0.5], 0.5, false)[0];
  const ok = entering === 4 && swapped === 1 && near != null && far == null && !away;
  if (!ok) bad++;
  console.log(`${ok ? "✓" : "✗"} 走進畫面：從旁邊進來留著 ${entering} 幀歷史、交錯換人只剩 ${swapped} 幀；第一幀很近 ${near != null ? "判斷" : "不判斷"}、很遠 ${far == null ? "先等" : "判斷"}；正在遠離 ${away ? "響" : "不響"}`);
}
console.log(bad ? `\n失敗：${bad} 處不一致（共 ${frames} 幀）` : `\n全部一致：${frames} 幀＋晃動補償測試${edge ? `（其中 ${edge} 幀數值剛好在決策樹分界上，判斷結果相同）` : ""}`);
process.exit(bad ? 1 : 0);
