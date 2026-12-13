// 一致性測試：同一批影片的原始框，JS（js/hybrid.js）與離線驗證的 Python（hybrid_system.py）每一幀的結果要相同。
// 測試資料 tests/hybrid-fixtures.json 由 AI碰撞模型_市賽/程式/export_model.py 產生（Python 的逐幀答案）。
//   node tests/hybrid-parity.mjs
import { readFileSync } from "node:fs";
import { HybridJudge } from "../js/hybrid.js";

const spec = JSON.parse(readFileSync(new URL("../models/hybrid-model.json", import.meta.url), "utf8"));
const fixtures = JSON.parse(readFileSync(new URL("./hybrid-fixtures.json", import.meta.url), "utf8"));
const TOL = 1e-6;
let frames = 0, bad = 0;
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
      if (!j.raw || j.raw.some((v, i) => !close(v, e.raw[i]))) diffs.push("原始框序列");
      if (!j.mf || j.mf.some((v, i) => !close(v, e.mf[i]))) diffs.push(`數學特徵 JS ${j.mf?.map(v => v.toFixed(4))} Py ${e.mf.map(v => v.toFixed(4))}`);
      if (!close(j.r, e.r)) diffs.push(`r JS ${j.r} Py ${e.r}`);
      if (!close(j.p, e.p)) diffs.push(`p JS ${j.p} Py ${e.p}`);
      for (const k of ["young", "hit", "urgent"]) if (j[k] !== e[k]) diffs.push(`${k} JS ${j[k]} Py ${e[k]}`);
      if (diffs.length) { bad++; if (bad <= 20) console.log(`✗ ${fx.clip} 軌跡${tid} t=${t}：${diffs.join("；")}`); }
    }
  }
  if (matched !== fx.frames.length) { bad++; console.log(`✗ ${fx.clip}：Python ${fx.frames.length} 幀，JS 只對到 ${matched} 幀`); }
  const sameAlert = firstAlert == null ? fx.firstAlert == null : fx.firstAlert != null && Math.abs(firstAlert - fx.firstAlert) < 1e-9;
  if (!sameAlert) bad++;
  console.log(`${sameAlert ? "✓" : "✗"} ${fx.clip}：${matched} 幀；第一次警示 JS ${firstAlert} ／ Python ${fx.firstAlert}`);
}
console.log(bad ? `\n失敗：${bad} 處不一致（共 ${frames} 幀）` : `\n全部一致：${frames} 幀`);
process.exit(bad ? 1 : 0);
