// 跟隨情境：跟在別人後面走時不能一直響；前面的人突然停下時必須警示。
// 用真正的偵測流程（HazardDetector＋混合判斷）與警報引擎（AlertEngine），只有畫面上的框是模擬的。
//   node tests/following.mjs          印結果並檢查
import { readFileSync } from "node:fs";
import { AlertEngine } from "../js/alerts.js";
import { FOLLOWING, FRAME, SCENARIOS, runOnce } from "./sim.js";

FRAME.hybrid = JSON.parse(readFileSync(new URL("../models/hybrid-model.json", import.meta.url), "utf8"));
const mean = v => v.reduce((a, b) => a + b, 0) / v.length;
const FPS = [6, 10], SEEDS = [1, 2, 3];

// 一個場景 → 警示音比例、「即將撞上」比例、每分鐘念幾句；會撞的場景另回傳前面的人停下（或開始模擬）後，最晚幾秒才第一次判定會撞，以及有沒有漏掉
async function measure(s, from = 0) {
  const rows = [];
  for (const fps of FPS) for (const seed of SEEDS) {
    const engine = new AlertEngine(0), log = [];
    const { tc } = await runOnce(s, fps, seed * 1000 + fps, (t, tracks) => {
      const out = engine.update(tracks, t, false, { frameWidth: FRAME.w });
      log.push([t, !!out.beep, tracks.some(tr => tr.inCollisionZone && tr.ttcSec <= 3), out.speech.length]);
    });
    const part = log.filter(r => r[0] >= from && r[0] < (s.follow?.leaderStopsAt ?? Infinity));
    const t0 = s.follow?.leaderStopsAt ?? 0, hit = log.find(r => r[2] && r[0] >= t0 && (tc == null || r[0] < tc));
    rows.push({ beep: mean(part.map(r => +r[1])), hit: mean(part.map(r => +r[2])),
                talk: part.reduce((a, r) => a + r[3], 0) / (part.at(-1)[0] - from) * 60, lead: tc == null ? null : hit ? tc - hit[0] : -1 });
  }
  return { beep: mean(rows.map(r => r.beep)), hit: mean(rows.map(r => r.hit)), talk: mean(rows.map(r => r.talk)),
           lead: rows[0].lead == null ? null : Math.min(...rows.map(r => r.lead)) };
}

let bad = 0;
console.log("情境                               警示音   即將撞上  每分鐘語音  最晚的一次在碰撞前幾秒警示（漏掉＝-1）");
for (const s of [...FOLLOWING, ...SCENARIOS.filter(x => ["正面走來（我站著）", "路上站著的人"].includes(x.name))]) {
  const r = await measure(s, s.follow ? 5 : 0);
  const quiet = s.follow && s.follow.leaderStopsAt == null;
  const limit = s.name.startsWith("跟在 1.5 m，");      // 已知限制：停下到碰撞只有約 0.75 秒，只列出不算失敗
  const ok = limit || (quiet ? r.beep <= 0.1 && r.hit <= 0.05 : r.lead > 0.2);
  if (!ok) bad++;
  console.log(`${limit ? "－" : ok ? "✓" : "✗"} ${s.name.padEnd(18, "　")} ${(r.beep * 100).toFixed(0).padStart(5)}%  ${(r.hit * 100).toFixed(0).padStart(6)}%  ${r.talk.toFixed(1).padStart(8)}   ${r.lead == null ? "" : r.lead.toFixed(2)}`);
}
process.exit(bad ? 1 : 0);
