// 自動測試：由 Python 版 tests/ 改寫，確認 JavaScript 版的計算結果與原本一致。
// 開啟 tests/index.html 即可執行；加上 ?model=1 會再用真實模型跑公車照片的整合測試。
import { C, applyUserSettings, classLabel, targetClassIds, COCO_NAMES } from "../js/config.js";
import * as A from "../js/analysis.js";
import { AlertEngine, alertLevelOf, sceneSummary, speedDescription, frameSummary } from "../js/alerts.js";
import { toCsv, parseOverrides, frameTimes, ttcError, parseLabels, clipAlert, evaluateClips, labelTemplate, boxNoise } from "./video-core.js";
import { ByteTracker } from "../js/tracker.js";
import { HazardDetector } from "../js/detector.js";
import { CameraMotionEstimator, cameraPitchDeg } from "../js/motion.js";
import { keepLargestComponent, maskElongation } from "../js/yolo.js";
import { downloadWithRetry, INTEGRITY, sha256Hex } from "../js/ort.js";
import { findGroundSteps, trafficLightColor, crosswalkStripes, SceneCues, pickLight, pedestrianSignals } from "../js/scene.js";
import { FieldLog } from "../js/fieldlog.js";
import { AudioOutput } from "../js/audio.js";

const tests = [];
const test = (name, fn) => tests.push([name, fn]);
function assert(cond, msg = "assert failed") { if (!cond) throw new Error(msg); }
const eq = (a, b, msg) => assert(JSON.stringify(a) === JSON.stringify(b), `${msg || ""} 期望 ${JSON.stringify(b)}，實際 ${JSON.stringify(a)}`);
const close = (a, b, tol = 1e-9) => assert(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `期望約 ${b}，實際 ${a}`);

function track(o = {}) {
  return { trackId: 1, label: "行人", rawLabel: "person", box: [280, 100, 360, 400], state: "GREEN",
    occupancyRatio: 0.05, horizontalPosition: "center", speedPctS: 0, speedSource: "approach", speedLevel: "slow",
    ttcSec: Infinity, inCollisionZone: false, collisionProbability: 0, proximityLevel: "GREEN",
    distanceM: Infinity, distanceAgrees: true, ...o };
}
const texts = u => u.speech.map(s => s[0]);
const hazard = (distanceM = 1.4, kind = "overhead") => ({ kind, label: C.STATIC_TEXT[kind], box: [260, 40, 380, 160],
  distanceM, horizontalPosition: "center" });

// ---------- test_analysis.py ----------
test("距離分級與遲滯", () => {
  eq(A.classifyProximity(0.05), "GREEN");
  eq(A.classifyProximity(0.12), "ORANGE");
  eq(A.classifyProximity(0.30), "RED");
  const justBelow = C.PROXIMITY_RED_RATIO * 0.95;
  eq(A.classifyProximity(justBelow), "ORANGE");
  eq(A.classifyProximity(justBelow, "RED"), "RED");
});
test("距離門檻依物體大小放大", () => {
  eq(A.classifyProximity(0.30, null, C.PROXIMITY_CLASS_SCALE.person), "RED");
  eq(A.classifyProximity(0.30, null, C.PROXIMITY_CLASS_SCALE.car), "ORANGE");
  assert(Math.max(...A.proximityThresholds(10)) <= C.PROXIMITY_MAX_RATIO);
});
test("速度分級與遲滯", () => {
  eq(A.classifyGrowth(5), "slow");
  eq(A.classifyGrowth(30), "medium");
  eq(A.classifyGrowth(80), "fast");
  eq(A.classifyGrowth(C.GROWTH_RUN_MIN_PCT_S * 0.9, "fast"), "fast");
});
test("橫向速度只計算朝行走路徑移動的", () => {
  eq(A.lateralRate(-300, 600, 640, 100), 3);
  eq(A.lateralRate(300, 600, 640, 100), 0);
  eq(A.lateralRate(300, 320, 640, 100), 3);
});
test("橫向速度刻度對齊面積變化率門檻", () => {
  eq(A.lateralToSpeedPct(0), 0);
  eq(A.lateralToSpeedPct(C.LATERAL_MEDIUM_RATE), C.GROWTH_WALK_MAX_PCT_S);
  eq(A.lateralToSpeedPct(C.LATERAL_FAST_RATE), C.GROWTH_RUN_MIN_PCT_S);
  eq(A.lateralToSpeedPct(999), C.GROWTH_GAUGE_MAX_PCT_S);
});
test("碰撞風險跟著顏色", () => {
  eq(A.combinedRiskPct(0, 0, "GREEN", 0, "slow"), 0);
  assert(A.combinedRiskPct(0, 0.01, "ORANGE", 0, "slow") >= C.PROBABILITY_ORANGE_PCT);
  assert(A.combinedRiskPct(0, 0.01, "GREEN", 0, "fast") >= C.PROBABILITY_RED_PCT);
  eq(A.combinedRiskPct(0, 0.9, "RED", 0, "slow"), 100);
});
test("τ⁻¹ 信賴下界：比中位數保守，沒有雜訊時兩者相同", () => {
  const ts = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], clean = ts.map(t => 100 / (1 - t / 3)), noisy = clean.map((h, i) => h + (i % 2 ? 3 : -3));
  close(A.loomingRate(ts, clean, 1.645), A.loomingRate(ts, clean), 1e-6);
  assert(A.loomingRate(ts, noisy, 1.645) < A.loomingRate(ts, noisy) && A.loomingRate(ts, noisy, 1.645) > 0);
});
test("TTC 公式", () => {
  eq(A.computeTtc(200, 100), 2);
  eq(A.computeTtc(200, 0), Infinity);
});
test("相對 TTC 門檻（實驗開關）：遠處小框快速靠近也算得出來，關掉時維持原樣", () => {
  // 32 px 高、每秒長 8 px：TTC 4 秒，但低於固定的 15 px/s（焦距 430 換算後約 9.2 px/s）
  const saved = C.TTC_FLOOR_NORMALIZED;
  try {
    C.TTC_FLOOR_NORMALIZED = false;
    eq(A.computeTtc(32, 8), Infinity);
    C.TTC_FLOOR_NORMALIZED = true;
    eq(A.computeTtc(32, 8), 4);
    eq(A.computeTtc(400, 20), Infinity);   // 大框每秒只長 5%：TTC 20 秒，不算
    eq(A.computeTtc(10, 1.5), Infinity);   // 低於絕對下限（3 px/s 換算後約 1.8）：當成抖動
  } finally { C.TTC_FLOOR_NORMALIZED = saved; }
});
test("線性回歸斜率", () => {
  close(A.linearSlope([0, 1, 2, 3], [1, 3, 5, 7]), 2);
  close(A.linearSlope([10, 10.5, 11], [0, 1, 2.2]), 2.2);
  eq(A.linearSlope([1, 1, 1], [1, 2, 3]), 0);
});

// ---------- test_alerts.py ----------
test("過近：念一次、持續時每 5 秒重複、一直有警示音", () => {
  const engine = new AlertEngine(0);
  const red = [track({ proximityLevel: "RED", occupancyRatio: 0.4, horizontalPosition: "left" })];
  const first = engine.update(red, 0, false);
  eq(texts(first), ["左前方，行人很近"]);
  assert(first.alarmOn.proximity && first.beep);
  const spoken = [];
  let t = 0;
  while (t < C.ALARM_VOICE_REPEAT_SEC + 0.05) {
    t = Math.round((t + 0.1) * 100) / 100;
    const u = engine.update(red, t, false);
    assert(u.alarmOn.proximity && u.beep);
    texts(u).forEach(x => spoken.push([t, x]));
  }
  eq(spoken, [[C.ALARM_VOICE_REPEAT_SEC, "左前方，行人很近"]]);
});
test("語音念完前警報不解除", () => {
  const engine = new AlertEngine(0);
  engine.update([track({ proximityLevel: "RED" })], 0, false);
  assert(engine.update([], 1, true).alarmOn.proximity);
  assert(engine.update([], 2, false).alarmOn.proximity);
  assert(!engine.update([], 2 + C.ALARM_RELEASE_HOLD_SEC + 0.1, false).alarmOn.proximity);
});
test("橫越用「橫越」的說法", () => {
  const engine = new AlertEngine(0);
  const u = engine.update([track({ label: "機車", rawLabel: "motorcycle", speedLevel: "fast", speedSource: "lateral",
    speedPctS: 90, horizontalPosition: "right" })], 0, false);
  eq(texts(u), ["右前方，機車橫越"]);
  assert(u.alarmOn.speed && u.beepPan >= -1 && u.beepPan <= 1);
});
test("警示音方向跟著物體", () => {
  const engine = new AlertEngine(0);
  const left = engine.update([track({ proximityLevel: "RED", box: [0, 100, 80, 400] })], 0, false, { frameWidth: 640 });
  const right = engine.update([track({ proximityLevel: "RED", box: [560, 100, 640, 400] })], 1, false, { frameWidth: 640 });
  assert(left.beepPan < -0.5 && right.beepPan > 0.5);
});
test("即將撞上：每次靠近只報一次、優先權最高", () => {
  const engine = new AlertEngine(0);
  const hit = [track({ ttcSec: 2.5, inCollisionZone: true })];
  eq(engine.update(hit, 0, false).speech, [["注意，正前方行人", C.SPEECH_PRIORITY.notice]]);
  eq(engine.update(hit, 0.5, false).speech, []);
  engine.update([], 1, false);
  assert(engine.update(hit, 5, false).speech.length);
});
test("框重疊不會誤報危險", () => {
  const engine = new AlertEngine(0);
  const a = track({ trackId: 1, box: [100, 100, 300, 400] });
  const b = track({ trackId: 2, label: "汽車", rawLabel: "car", box: [150, 150, 400, 420] });
  for (let t = 0; t < 5; t++) eq(engine.update([a, b], t, false).speech, []);
});
test("光線不足提醒", () => {
  const engine = new AlertEngine(0);
  assert(!engine.update([], 0, false, { brightness: 30 }).lowLight);
  const u = engine.update([], C.LOW_LIGHT_HOLD_SEC + 0.1, false, { brightness: 30 });
  assert(u.lowLight);
  eq(texts(u), [C.LOW_LIGHT_TEXT]);
  eq(texts(engine.update([], C.LOW_LIGHT_HOLD_SEC + 1, false, { brightness: 30 })), []);
  assert(!engine.update([], 10, false, { brightness: 200 }).lowLight);
});

// ---------- test_improvements.py ----------
test("時間窗回歸：優先近 1 秒、至少 3 幀", () => {
  const range = n => [...Array(n).keys()];
  eq(A.regressionWindow(range(8).map(t => [t / 10, 0, 0, 0]), 0.7).length, 8);
  eq(A.regressionWindow(range(8).map(t => [t * 0.3, 0, 0, 0]), 2.1).length, 4);
  eq(A.regressionWindow(range(8).map(t => [t * 2, 0, 0, 0]), 14).length, C.TRAJECTORY_MIN_FRAMES);
});
test("比例法距離", () => {
  close(A.ratioDistanceM(C.PROXIMITY_ORANGE_RATIO), C.RATIO_REFERENCE_DISTANCE_M);
  close(A.ratioDistanceM(C.PROXIMITY_ORANGE_RATIO / 4), 2 * C.RATIO_REFERENCE_DISTANCE_M);
  close(A.ratioFromDistance(A.ratioDistanceM(0.07)), 0.07);
});
test("遮擋與截斷時降低比例法權重", () => {
  eq([...A.truncationSides([0, 100, 200, 480], 640, 480)].sort(), ["bottom", "left"]);
  assert(A.isOccluded("person", 0.2) && !A.isOccluded("person", 0.5));
  const [fused, occluded, sides] = A.distanceEstimates("person", [300, 100, 380, 380], 0.01, 0.2, 640, 480);
  assert(occluded && !sides.size);
  const pinhole = A.pinholeDistanceM("person", 280, 640);
  assert(Math.abs(fused - pinhole) < Math.abs(A.ratioDistanceM(0.01) - pinhole) / 3);
  assert(A.effectiveOccupancy(0.01, fused, occluded, sides) > 0.01);
});
test("融合距離略過無效值", () => {
  eq(A.fuseDistance([[2, 1], [Infinity, 1], [4, 0]]), 2);
  eq(A.fuseDistance([[Infinity, 1]]), Infinity);
});

function groundDisparity(w = 640, h = 480) {
  const data = new Float32Array(w * h);
  for (let y = 0; y < h; y++) data.fill(Math.max(y - h / 2, 1) / (h / 2), y * w, (y + 1) * w);
  return { data, width: w, height: h };
}
function fillRect(d, x0, y0, x1, y1, v) { for (let y = y0; y < y1; y++) d.data.fill(v, y * d.width + x0, y * d.width + x1); }
test("空曠的路沒有障礙", () => eq(A.findDepthHazards(groundDisparity(), 320), []));
test("頭部高度的樹枝", () => {
  const d = groundDisparity();
  fillRect(d, 260, 60, 400, 160, 3);
  const hz = A.findDepthHazards(d, 320);
  eq(hz.map(h => h.kind), ["overhead"]);
  close(hz[0].distanceM, A.groundDistanceM(640, 480) / 3, 0.05);
  eq(A.findDepthHazards(d, 560), []);
});
test("從上到下的柱子是障礙物", () => {
  const d = groundDisparity();
  fillRect(d, 300, 0, 340, 440, 4);
  const hz = A.findDepthHazards(d, 320);
  eq(hz.map(h => h.kind), ["obstacle"]);
  eq(hz[0].box[1], 0);
});
test("已追蹤的物體不算障礙", () => {
  const d = groundDisparity();
  fillRect(d, 280, 60, 360, 440, 3);
  const ex = new Uint8Array(640 * 480);
  for (let y = 60; y < 440; y++) ex.fill(1, y * 640 + 280, y * 640 + 360);
  eq(A.findDepthHazards(d, 320, C.COLLISION_ZONE_RATIO, ex), []);
});
test("倒車雷達：越近越急、音高固定", () => {
  eq(A.beepLevel(3), "far"); eq(A.beepLevel(Infinity), "far");
  eq(A.beepLevel(1.5), "near");
  eq(A.beepLevel(0.6), "close"); eq(A.beepLevel(5, true), "close");
  const [far, near, cl] = ["far", "near", "close"].map(A.beepPattern);
  assert(far[0] === near[0] && near[0] === cl[0] && cl[0] === C.BEEP_FREQ_HZ);
  assert(far[2] > near[2] && near[2] > cl[2]);
});

// 隨機紋理（8×8 方塊放大後模糊），模擬 Python 測試的 textured_image
function texturedImage(seed = 1, w = 640, h = 480) {
  let s = seed;
  const rand = () => (s = (s * 1103515245 + 12345) % 2147483648) / 2147483648;
  const cells = Array.from({ length: (h / 8) * (w / 8) }, () => rand() * 255);
  const img = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) img[y * w + x] = cells[(y >> 3) * (w / 8) + (x >> 3)];
  return img;
}
function crop(img, w, h, x0, x1) {
  const out = new Float32Array((x1 - x0) * h);
  for (let y = 0; y < h; y++) out.set(img.subarray(y * w + x0, y * w + x1), y * (x1 - x0));
  return out;
}
test("背景比對量得到鏡頭左右轉動", () => {
  const base = texturedImage();
  const est = new CameraMotionEstimator("flow");
  est.update(crop(base, 640, 480, 40, 600), 560, 480, 0);
  const m = est.update(crop(base, 640, 480, 30, 590), 560, 480, 0.1);   // 內容往右移 10 像素
  eq(m.source, "flow");
  assert(Math.abs(m.vx - 100) < 15, `vx=${m.vx}`);
  assert(Math.abs(m.vy) < 15, `vy=${m.vy}`);
});
test("背景比對：固定鏡頭量到 0", () => {
  const base = texturedImage(7);
  const est = new CameraMotionEstimator("flow");
  est.update(base, 640, 480, 0);
  const m = est.update(base, 640, 480, 0.1);
  eq(m.vx, 0); eq(m.vy, 0);
});
test("陀螺儀角速度換算成像素", () => {
  const est = new CameraMotionEstimator("gyro");
  const img = texturedImage();
  est.update(img, 640, 480, 0, { gyro: [0, 0] });
  const m = est.update(img, 640, 480, 0.1, { gyro: [0.2, 0] });
  eq(m.source, "gyro");
  close(m.vx, A.focalPx(640) * 0.2 * C.GYRO_GAIN);
});
test("行走路徑跟著平均朝向", () => {
  const est = new CameraMotionEstimator("gyro");
  const img = texturedImage();
  let t = 0, m;
  for (let i = 0; i < 10; i++) { est.update(img, 640, 480, t, { gyro: [0, 0] }); t += 0.1; }
  for (let i = 0; i < 3; i++) { m = est.update(img, 640, 480, t, { gyro: [0.5, 0] }); t += 0.1; }
  assert(m.pathCenterX > 320);
});
test("靜態障礙：簡短語音＋警示音，越近越急", () => {
  const engine = new AlertEngine(0);
  const u = engine.update([], 0, false, { staticHazards: [hazard()] });
  eq(u.speech, [["正前方，頭上有障礙", C.SPEECH_PRIORITY.static]]);
  assert(u.alarmOn.static);
  eq(u.beep, A.beepPattern("near"));
  eq(engine.update([], 0.1, false, { staticHazards: [hazard(0.6)] }).beep, A.beepPattern("close"));
  const quiet = engine.update([], 0.1 + C.ALARM_RELEASE_HOLD_SEC + 0.1, false);
  assert(!quiet.alarmOn.static && quiet.beep === null);
});
test("同時只有一種聲音、一句語音", () => {
  const engine = new AlertEngine(0);
  const nearPerson = track({ trackId: 1, proximityLevel: "RED", distanceM: 1.5, horizontalPosition: "left", box: [0, 100, 120, 400] });
  const fastBike = track({ trackId: 2, label: "機車", rawLabel: "motorcycle", speedLevel: "fast", speedSource: "lateral", speedPctS: 90,
    distanceM: 4, ttcSec: 2, horizontalPosition: "right", box: [520, 100, 640, 400] });
  let u = engine.update([nearPerson, fastBike], 0, false, { staticHazards: [hazard(0.8)] });
  assert(AlertEngine.KINDS.every(k => u.alarmOn[k]));
  eq(u.speech.length, 1);
  eq(u.beep, A.beepPattern("close"));
  assert(Math.abs(u.beepPan) < 0.5);
  u = engine.update([track({ trackId: 3, ttcSec: 1, inCollisionZone: true, distanceM: 5 })], 0.1, false);
  eq(u.speech, [["停，正前方行人", C.SPEECH_PRIORITY.urgent]]);
  eq(u.beep, A.beepPattern("close"));
});
test("幀率過低提醒", () => {
  const engine = new AlertEngine();
  let t = 0;
  const ups = [];
  while (t < C.LOW_FPS_HOLD_SEC + C.LOW_FPS_VOICE_AFTER_SEC + 1) { ups.push(engine.update([], t, false)); t += 0.5; }
  assert(ups[ups.length - 1].lowFps);
  eq(ups.flatMap(texts).filter(x => x === C.LOW_FPS_TEXT).length, 1);
  const ok = new AlertEngine();
  let u;
  t = 0;
  while (t < C.LOW_FPS_HOLD_SEC + 1) { u = ok.update([], t, false); t += 0.1; }
  assert(!u.lowFps);
});

// ---------- 新增：設定檔、追蹤器、遮罩 ----------
test("settings.json：打錯名稱或型別不符時略過", () => {
  const target = { A_B: 1.5, FLAG: true, MAP: { x: 1, y: 2 } };
  const warnings = applyUserSettings({ _note: "註解", A_B: 2, FLAG: "yes", MAP: { y: 5 }, TYPO: 1, lower: 3 }, target);
  eq(target, { A_B: 2, FLAG: true, MAP: { x: 1, y: 5 } });
  eq(warnings.length, 3);
});
test("模型與執行環境的雜湊跟網站上的檔案一致（換模型時要一起更新 js/ort.js 的 INTEGRITY）", async () => {
  for (const [name, want] of Object.entries(INTEGRITY)) {
    const url = (name.endsWith(".wasm") ? "../vendor/ort/" : "../models/") + name;
    const res = await fetch(url, { cache: "no-store" });
    assert(res.ok, `${name} 讀不到`);
    eq(await sha256Hex(new Uint8Array(await res.arrayBuffer())), want, name);
  }
});
test("settings.json：安全門檻超出範圍、外部模型網址、打開消融開關都略過（威脅模型 R02）", () => {
  const target = { TTC_DANGER_SEC: 3, TTC_URGENT_SEC: 1.8, MODEL_URL: "models/a.onnx", ABLATE_LANDING: false };
  const warnings = applyUserSettings({ TTC_DANGER_SEC: 0.1, TTC_URGENT_SEC: 2, MODEL_URL: "https://evil.example/m.onnx", ABLATE_LANDING: true }, target);
  eq(target, { TTC_DANGER_SEC: 3, TTC_URGENT_SEC: 2, MODEL_URL: "models/a.onnx", ABLATE_LANDING: false });
  eq(warnings.length, 3);
  applyUserSettings({ MODEL_URL: "models/b.onnx" }, target);
  eq(target.MODEL_URL, "models/b.onnx");
  // 門檻換算的基準焦距打錯（0）會讓所有門檻變成無限大、什麼都不追蹤：要略過
  const t2 = { THRESHOLD_FOCAL_PX: 700 };
  eq(applyUserSettings({ THRESHOLD_FOCAL_PX: 0 }, t2).length, 1);
  eq(t2.THRESHOLD_FOCAL_PX, 700);
});
test("追蹤器：走路晃動中漏抓一幀，用實際累積的鏡頭位移推算，ID 不變", () => {
  // 手機半步換一次方向：漏抓期間畫面實際只移了 +10 px，但「現在」的轉動速度是往回 -300 px/s
  const run = useOffset => {
    const saved = C.TRACK_GMC_OFFSET;
    C.TRACK_GMC_OFFSET = useOffset;
    try {
      const tr = new ByteTracker(), det = x => [{ box: [x, 100, x + 60, 300], score: 0.9, rawLabel: "person" }];
      const a = tr.update(det(100), 0, { vx: 0, vy: 0, offsetX: 0, offsetY: 0 })[0].id;
      tr.update([], 0.25, { vx: 300, vy: 0, offsetX: 6, offsetY: 0 });
      const b = tr.update(det(110), 0.5, { vx: -300, vy: 0, offsetX: 10, offsetY: 0 })[0].id;
      return a === b;
    } finally { C.TRACK_GMC_OFFSET = saved; }
  };
  assert(!run(false), "（對照）用現在的轉動速度乘時間會配不上");
  assert(run(true), "用累積位移要配得上，ID 不變");
});
test("追蹤器：漏抓兩次後 ID 不變", () => {
  const tr = new ByteTracker();
  const det = (x, score = 0.9) => ({ box: [x, 100, x + 80, 300], score, rawLabel: "person" });
  const ids = [];
  ids.push(tr.update([det(100), det(400)], 0).map(o => o.id));
  ids.push(tr.update([det(105), det(405)], 0.1).map(o => o.id));
  tr.update([], 0.2); tr.update([], 0.3);                         // 漏抓兩次
  ids.push(tr.update([det(120), det(420)], 0.4).map(o => o.id));
  eq(ids[0], [1, 2]); eq(ids[1], [1, 2]); eq(ids[2], [1, 2]);
});
test("追蹤器：低信心框延續既有物體、但不建立新物體", () => {
  const tr = new ByteTracker();
  tr.update([{ box: [100, 100, 180, 300], score: 0.9, rawLabel: "person" }], 0);
  const out = tr.update([{ box: [102, 100, 182, 300], score: 0.15, rawLabel: "person" },
                         { box: [400, 100, 480, 300], score: 0.15, rawLabel: "person" }], 0.1);
  eq(out.map(o => o.id), [1]);
});
test("追蹤器：信心高馬上算，信心普通要連續看到三次", () => {
  const tr = new ByteTracker();
  eq(tr.update([{ box: [100, 100, 180, 300], score: 0.9, rawLabel: "person" }], 0.1).length, 1);
  const slow = new ByteTracker(), det = x => [{ box: [100 + x, 100, 180 + x, 300], score: 0.5, rawLabel: "person" }];
  eq(slow.update(det(0), 0.1), []);
  eq(slow.update(det(2), 0.2), []);
  eq(slow.update(det(4), 0.3).length, 1);
});
test("遮罩：只留最大連通區域、長條形長寬比高", () => {
  const w = 10, h = 10, m = new Uint8Array(w * h);
  for (let y = 0; y < 8; y++) m[y * w + 1] = 1, m[y * w + 2] = 1;   // 2×8 長條
  m[9 * w + 9] = 1;                                                // 孤立雜點
  eq(keepLargestComponent(m, w, h), 16);
  eq(m[9 * w + 9], 0);
  assert(maskElongation({ data: m, gw: w, gh: h }) > 3);
});

// ---------- 真實模型整合測試（?model=1）----------
async function modelTests(log) {
  const { YoloSegmenter } = await import("../js/yolo.js");
  const { HazardDetector } = await import("../js/detector.js");
  const img = new Image();
  img.src = "bus.png";
  await img.decode();
  const canvas = document.createElement("canvas");
  canvas.width = img.width; canvas.height = img.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const frame = { canvas, imageData: ctx.getImageData(0, 0, canvas.width, canvas.height), width: canvas.width, height: canvas.height };
  C.USE_WEBGPU = false;
  const yolo = await YoloSegmenter.load();
  const t0 = performance.now();
  const raw = await yolo.detect(canvas, frame.width, frame.height);
  const ms = performance.now() - t0;
  const strong = raw.filter(d => d.score >= 0.4).map(d => ({ label: d.rawLabel, score: +d.score.toFixed(3), box: d.box,
    area: yolo.buildMask(d)?.area }));
  log(`YOLO（${yolo.backend}）${ms.toFixed(0)} ms：${JSON.stringify(strong)}`);
  const persons = strong.filter(d => d.label === "person").length, buses = strong.filter(d => d.label === "bus").length;
  assert(persons >= 3 && buses === 1, "公車照片應找到至少 3 個行人與 1 台公車");
  const bus = strong.find(d => d.label === "bus");
  if (yolo.proto) assert(Math.abs(bus.area - 92309) / 92309 < 0.15, `公車遮罩面積 ${bus.area} 與 Python 版 92309 差太多`);   // 輕量模型沒有輪廓

  // 漏抓兩幀後追蹤 ID 不變（對應 Python 的 test_track_ids_survive_missed_frames）
  const det = new HazardDetector(yolo, null);
  let r1 = [];
  for (let i = 0; i < 6; i++) r1 = await det.process(frame, i * 0.1);
  const ids1 = r1.map(t => t.trackId).sort((a, b) => a - b);
  const blank = document.createElement("canvas");
  blank.width = frame.width; blank.height = frame.height;
  const bctx = blank.getContext("2d", { willReadFrequently: true });
  bctx.fillStyle = "#777"; bctx.fillRect(0, 0, blank.width, blank.height);
  const blankFrame = { canvas: blank, imageData: bctx.getImageData(0, 0, blank.width, blank.height), width: blank.width, height: blank.height };
  await det.process(blankFrame, 0.6);
  let r2 = [];
  for (let i = 7; i < 10; i++) r2 = await det.process(frame, i * 0.1);
  const ids2 = r2.map(t => t.trackId).sort((a, b) => a - b);
  log(`追蹤 ID：${JSON.stringify(ids1)} → ${JSON.stringify(ids2)}；類別 ${r2.map(t => t.label).join("、")}`);
  assert(ids1.length >= 4, "應追蹤到至少 4 個物體");
  eq(ids2, ids1, "漏抓後 ID 應不變");
  const busTrack = r2.find(t => t.rawLabel === "bus");
  log(`公車：距離 ${busTrack.distanceM.toFixed(1)} m、${busTrack.proximityLevel}、風險 ${busTrack.collisionProbability}%`);
}

// ---------- 依作品說明書的核心主張（對應 tests/test_blind_user.py）----------
function headOn(distanceM, speed = 1.5, focal = C.CAMERA_FOCAL_LENGTH_PX, cameraM = 1.2, personM = 1.7) {
  const height = focal * personM / distanceM, below = focal * cameraM / distanceM;
  return { height, dhDt: height * speed / distanceM, footY: Math.min(240 + below, 480), vy: below * speed / distanceM };
}
const collide = o => A.predictCollision({ objectWidth: 80, frameWidth: 640, frameHeight: 480, vx: 0, vy: 0,
  pathRatio: C.COLLISION_ZONE_RATIO, ...o });
test("公式 3-6：正面走來的行人整個危險區間都判定會撞上", () => {
  for (const d of [4.5, 4, 3.5, 3, 2, 1.5]) {
    const w = headOn(d);
    const [ttc, , hit] = collide({ footX: 320, footY: w.footY, objectWidth: w.height * 0.35, vy: w.vy, height: w.height, dhDt: w.dhDt });
    assert(hit, `${d} 公尺、TTC ${ttc} 秒應判定會撞上`);
  }
});
test("側向通過與往上退去的物體不算會撞上", () => {
  assert(!collide({ footX: 600, footY: 420, vx: 60, vy: 30, height: 300, dhDt: 150 })[2]);
  assert(!collide({ footX: 320, footY: 60, objectWidth: 40, vy: -200, height: 100, dhDt: 50 })[2]);
});
test("等速趨近時 TTC 回歸沒有落後", () => {
  for (const [z0, v] of [[10, 1.5], [6, 0.7], [6, 3]]) {
    const ts = [...Array(10).keys()].map(i => i * 0.1), hs = ts.map(t => 1190 / (z0 - v * t));
    const truth = (z0 - v * 0.9) / v;
    close(1 / A.loomingRate(ts, hs), truth, 1e-6);
    assert(hs[9] / A.linearSlope(ts, hs) > truth);
  }
});
test("截斷補償：腳出畫面時改看框寬與頭頂", () => {
  const win = [...Array(8).keys()].map(i => { const z = 3 - 1.5 * i * 0.1; return [i * 0.1, 320, 480, 400, 150 / z, 200 / z, false]; });
  const truth = (3 - 1.5 * 0.7) / 1.5, ttc = sides => A.computeTtc(400, A.loomingDhDt(win, 400, new Set(sides)));
  assert(Math.abs(A.loomingDhDt(win, 400, new Set())) < 1e-6);
  close(ttc(["bottom"]), truth, 1e-6);
  close(ttc(["bottom", "left"]), truth, 1e-6);
  close(ttc(["bottom", "top"]), truth, 1e-6);
  const low = win.map(p => [...p.slice(0, 5), 10, false]);
  assert(Math.abs(A.loomingDhDt(low, 400, new Set(["bottom", "left"]))) < 1e-6);
});
test("鏡頭上仰時最下緣露出的一顆頭不算靠近，腳被切掉的高框要算", () => {
  const grow = [...Array(8).keys()].map(i => { const z = 3 - 1.5 * i * 0.1; return [i * 0.1, 320, 480, 240 / z, 100 / z, 200 / z, false]; });
  eq(A.loomingDhDt(grow, 60, new Set(["bottom"]), false, 480), 0);
  assert(A.loomingDhDt(grow, 300, new Set(["bottom"]), false, 480) > 0);
  // 腳被切掉時雙腿跑出畫面、框反而變窄：頭頂還在變大就是在靠近
  const narrowing = grow.map((p, i) => [p[0], p[1], p[2], 300, 200 - i * 5, p[5], false]);
  assert(A.loomingDhDt(narrowing, 300, new Set(["bottom"]), false, 480) > 0);
});
test("剛從側邊進來的物體不算 TTC，框底差幾像素也算截斷", () => {
  // 剛進來、頭還在畫面外（第 11 欄）：看得到的部分越來越多，不算靠近
  const win = [...Array(8).keys()].map(i => [i * 0.1, 320, 480, 100 + i * 20, 80, 60, true, false, false, null, true]);
  eq(A.loomingDhDt(win, 240, new Set(["left"])), 0);
  eq(A.loomingDhDt(win, 240, new Set(["right"])), 0);
  eq([...A.truncationSides([0, 100, 200, 472], 640, 480)].sort(), ["bottom", "left"]);
  const entering = [...Array(8).keys()].map(i => [i * 0.1, 320, 300, 100 + i * 40, (100 + i * 40) * 0.4, 60, i < 5]);
  assert(A.computeTtc(380, A.loomingDhDt(entering, 380, new Set())) < 3.5);
  eq(A.loomingDhDt(entering.map(p => [...p.slice(0, 6), true]), 380, new Set()), 0);
});
test("實拍 IMG_4571：頭比身體晚進畫面，進場那段的樣本不能拿來算 TTC（LOOMING_ENTRY_TRIM）", () => {
  // 斜向來人從右邊進來，4.633 秒腳也出了畫面（右＋下被切）那一幀的實際時間窗：[秒, 框高, 頭頂離地平線]。
  // 4.35 秒前頭還在畫面外，框上緣是肩膀；頭進來時頭頂到地平線從 78 跳到 145
  const rows = [[3.867, 291, 66], [3.9, 292, 68], [3.933, 318, 68], [3.967, 335, 69], [4, 344, 72], [4.033, 349, 72], [4.067, 354, 74],
    [4.1, 362, 77], [4.133, 365, 75], [4.167, 368, 75], [4.2, 372, 78], [4.233, 380, 85], [4.267, 389, 92], [4.3, 393, 97],
    [4.333, 411, 114], [4.367, 416, 119], [4.4, 431, 134], [4.433, 431, 136], [4.467, 432, 142], [4.5, 440, 145],
    [4.533, 446, 148], [4.567, 451, 147], [4.6, 460, 147], [4.633, 473, 148]];
  // 第 11 欄：頭還在畫面外（影片截圖約 4.45 秒頭才進來）
  const win = rows.map(([t, h, p5], i) => [t, 300, 600, h, 100, p5, true, i === rows.length - 1, false, null, t < 4.45]);
  const sides = new Set(["bottom", "right"]), saved = C.LOOMING_ENTRY_TRIM;
  // 對照：正面走來、只切下緣（沒有進場樣本），開不開都一樣算得出 TTC
  const frontal = [...Array(8).keys()].map(i => { const z = 3 - 1.5 * i * 0.1; return [i * 0.1, 320, 480, 400, 150 / z, 200 / z, false, true, false, null, false]; });
  const truth = (3 - 1.5 * 0.7) / 1.5;
  try {
    C.LOOMING_ENTRY_TRIM = false;
    assert(A.computeTtc(473, A.loomingDhDt(win, 473, sides, true, 640)) < 0.6, "（對照）不修剪時重現實拍的 0.45 秒");
    close(A.computeTtc(400, A.loomingDhDt(frontal, 400, new Set(["bottom"]))), truth, 1e-6);
    C.LOOMING_ENTRY_TRIM = true;
    // 頭進畫面之後頭頂到地平線幾乎不變（145–148）：不是快速靠近
    assert(A.computeTtc(473, A.loomingDhDt(win, 473, sides, true, 640)) > 3, "修剪後不該再算出緊急的 TTC");
    close(A.computeTtc(400, A.loomingDhDt(frontal, 400, new Set(["bottom"]))), truth, 1e-6);
  } finally { C.LOOMING_ENTRY_TRIM = saved; }
});
test("模擬也重現得出頭晚進畫面的假警報：從右前方很近處斜切進來、從面前 1.3 m 經過，不能喊危險／停（LOOMING_ENTRY_TRIM）", async () => {
  // 11-29 模擬器加入「頭在畫面外時框上緣是肩膀」之後，調參種子 21–36 × 每秒 4/7/10 幀：不修剪 2/48 次誤報、修剪 0/48
  const { EXTRA, runOnce } = await import("./sim.js");
  const s = EXTRA.find(x => x.name.startsWith("右前方很近處斜切進畫面"));
  // 這組亂數是在焦距 430（較廣的鏡頭）的模擬世界找到的，對照組固定在 430 重現；修剪後在 430 與目前的焦距都不能誤報
  const [saved, focal] = [C.LOOMING_ENTRY_TRIM, C.CAMERA_FOCAL_LENGTH_PX];
  try {
    C.CAMERA_FOCAL_LENGTH_PX = 430;
    C.LOOMING_ENTRY_TRIM = false;
    assert((await runOnce(s, 7, 26007)).first.DANGER != null, "（對照）不修剪時會誤報");
    C.LOOMING_ENTRY_TRIM = true;
    assert((await runOnce(s, 7, 26007)).first.DANGER == null, "修剪後不該誤報");
    C.CAMERA_FOCAL_LENGTH_PX = focal;
    assert((await runOnce(s, 7, 26007)).first.DANGER == null, "目前焦距、修剪後不該誤報");
  } finally { [C.LOOMING_ENTRY_TRIM, C.CAMERA_FOCAL_LENGTH_PX] = [saved, focal]; }
});
test("手機直拿與橫拿的焦距相同", () => {
  close(A.pinholeDistanceM("person", 238, 480, 640), A.pinholeDistanceM("person", 238, 640, 480));
  eq(A.focalPx(480, 640), C.CAMERA_FOCAL_LENGTH_PX);
  eq(A.focalPx(640, 480), C.CAMERA_FOCAL_LENGTH_PX);
});
test("焦距校正：12-04 腳架＋捲尺（IMG_4963）用框高算的距離和捲尺距離差不到 5%", () => {
  // 174 cm 同學站在捲尺標的 10/8/6/4 m；4K 直拍框高（3840 長邊）換算成偵測畫面 360×640：[捲尺距離 m, YOLO 框高 px]
  // （11-29 用書包間距校正出 430，但書包間距不準：同一支手機同樣 4K30，捲尺量到約 545）
  const real = [[10, 562.7], [8, 705.2], [6, 953.5], [4, 1441.9]].map(([d, h]) => [d, h * 640 / 3840]);
  const worst = () => Math.max(...real.map(([d, h]) => Math.abs(A.pinholeDistanceM("person", h, 360, 640) / d - 1)));
  assert(worst() < 0.05, `誤差 ${(worst() * 100).toFixed(1)}%`);
  const saved = C.CAMERA_FOCAL_LENGTH_PX;
  try {
    C.CAMERA_FOCAL_LENGTH_PX = 430; assert(worst() > 0.15, "（對照）書包估的 430 會少算兩成");
    C.CAMERA_FOCAL_LENGTH_PX = 700; assert(worst() > 0.2, "（對照）原本的焦距 700 會多算兩成以上");
  } finally { C.CAMERA_FOCAL_LENGTH_PX = saved; }
});
test("焦距校正後的鏡頭：正面騎來的腳踏車要提前 1.5 秒以上喊危險（太小不算的面積門檻跟著焦距換算）", async () => {
  // 鏡頭變廣、框變小，沿用配焦距 700 的面積門檻時，腳踏車要到約 15 m 才開始追蹤，只剩約 1.3 秒
  const { SCENARIOS, runOnce } = await import("./sim.js");
  const bike = SCENARIOS.find(s => s.name === "腳踏車正面騎來");
  const lead = async () => { const { tc, first } = await runOnce(bike, 10, 5010); return tc - (first.DANGER ?? tc); };
  // 對照組固定在較廣的鏡頭（焦距 430）重現：門檻和焦距差越多越明顯；目前焦距 545 差得少，不換算也來得及
  const [saved, focal] = [C.THRESHOLDS_FOLLOW_FOCAL, C.CAMERA_FOCAL_LENGTH_PX];
  try {
    C.CAMERA_FOCAL_LENGTH_PX = 430;
    C.THRESHOLDS_FOLLOW_FOCAL = false;
    const before = await lead();
    assert(before < 1.5, `（對照）焦距 430、沿用舊門檻時提前不到 1.5 秒，實際 ${before.toFixed(2)} 秒`);
    C.THRESHOLDS_FOLLOW_FOCAL = true;
    const wide = await lead();
    assert(wide >= 1.5, `焦距 430、門檻換算後提前 ${wide.toFixed(2)} 秒`);
  } finally { [C.THRESHOLDS_FOLLOW_FOCAL, C.CAMERA_FOCAL_LENGTH_PX] = [saved, focal]; }
  const after = await lead();
  assert(after >= 1.5, `提前 ${after.toFixed(2)} 秒`);
});
test("朝使用者靠近的「很快」不另外報：那就是注意／危險／停", () => {
  const engine = new AlertEngine(0);
  const fast = o => [track({ speedLevel: "fast", speedPctS: 70, ...o })];
  // 只是面積變得很快、沒有判定會撞上（遠處、人多時框亂跳）：不出聲
  for (let t = 0; t < 3; t += 0.5) { const u = engine.update(fast({ ttcSec: 2 }), t, false); eq(u.speech, []); eq(u.beep, null); }
  // 真的會撞上：照三級走
  eq(texts(engine.update(fast({ ttcSec: 2.8, inCollisionZone: true }), 3, false)), ["注意，正前方行人"]);
});
test("預測軌跡：穿過路徑算、往外離開不算", () => {
  assert(A.trajectoryOnCourse(320, 60, 640, 0, Infinity));
  assert(!A.trajectoryOnCourse(40, 60, 640, 0, Infinity));
  assert(A.trajectoryOnCourse(600, 60, 640, -400, Infinity));
  assert(!A.trajectoryOnCourse(500, 60, 640, 200, Infinity));
  assert(A.combinedRiskPct(0, 0.3, "RED", 0, "slow", 1, false) < C.PROBABILITY_RED_PCT);
});
test("從旁邊經過的物體不發警報，擋在路上的才發", () => {
  const engine = new AlertEngine(0);
  const u = engine.update([track({ proximityLevel: "RED", occupancyRatio: 0.4, onCourse: false })], 0, false);
  eq(u.speech, []); eq(u.beep, null); assert(!u.alarmOn.proximity);
  assert(engine.update([track({ proximityLevel: "RED", occupancyRatio: 0.4, onCourse: true })], 1, false).alarmOn.proximity);
});
test("遠處橫越的車不吵人", () => {
  const engine = new AlertEngine(0);
  const bike = d => track({ label: "機車", rawLabel: "motorcycle", speedLevel: "fast", speedSource: "lateral", speedPctS: 90, distanceM: d });
  eq(engine.update([bike(C.SPEED_ALERT_MAX_M + 5)], 0, false).beep, null);
  eq(texts(engine.update([bike(C.SPEED_ALERT_MAX_M - 3)], 1, false)), ["正前方，機車橫越"]);
});
test("第二個危險物體不會被吃掉", () => {
  const engine = new AlertEngine(0);
  const person = track({ trackId: 1, ttcSec: 2.5, inCollisionZone: true });
  const bike = track({ trackId: 2, label: "機車", rawLabel: "motorcycle", ttcSec: 2.5, inCollisionZone: true, horizontalPosition: "left" });
  eq(texts(engine.update([person], 0, false)), ["注意，正前方行人"]);
  const spoken = [];
  for (let t = 1; t < 4; t += 0.1) spoken.push(...texts(engine.update([person, bike], t, false)));
  eq(spoken, ["注意，左前方機車"]);
});
test("暫停不算慢，真的慢才提醒", () => {
  const engine = new AlertEngine();
  for (let t = 0; t < 5; t += 0.1) engine.update([], t, false);
  assert(!engine.update([], 30, false).lowFps);
  const slow = new AlertEngine();
  let u;
  for (let i = 0; i < 4; i++) u = slow.update([], i * 4, false);
  assert(u.lowFps);
});
test("滿版的人不會被深度圖讀成很遠", () => {
  const [fused, , sides] = A.distanceEstimates("person", [200, 0, 440, 480], 0.45, 0.55, 640, 480, 3.8);
  assert(sides.has("bottom") && fused < 1.5);
  const [cut] = A.distanceEstimates("person", [280, 200, 360, 478], 0.01, 0.1, 640, 480);
  assert(cut <= A.groundDistanceM(640, 480));
});
test("橫跨畫面的大車仍算 TTC，剛從側邊進來的不算", () => {
  const win = [...Array(8).keys()].map(i => [i * 0.1, 320, 300, 1000 / (5 - 0.05 * i), 700, 100, true]);
  assert(A.loomingDhDt(win, 200, new Set(["left", "right"])) > 0);
  assert(A.loomingDhDt(win, 200, new Set(["left"]), true) > 0);
  // 還沒到路徑：頭還在畫面外（第 11 欄）的不算；頭看得到的照算（SIDE_CUT_LOOMING：斜向來人方位角不變，一路貼著邊長大）
  eq(A.loomingDhDt(win.map(p => [...p, false, false, null, true]), 200, new Set(["left"])), 0);
  const saved = C.SIDE_CUT_LOOMING;
  try {
    C.SIDE_CUT_LOOMING = false;
    eq(A.loomingDhDt(win, 200, new Set(["left"])), 0, "（對照）關掉時貼邊的一律不算");
    C.SIDE_CUT_LOOMING = true;
    assert(A.loomingDhDt(win, 200, new Set(["left"])) > 0, "頭看得到、貼著邊長大的要算");
  } finally { C.SIDE_CUT_LOOMING = saved; }
});
test("深度圖門檻用校準過的比值", () => {
  const w = 64, h = 48, data = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = Math.max(1, y - h / 2) / (h / 2);
  const top = Math.floor(h * (1 - C.GROUND_STRIP_RATIO));
  const ground = A.median(data.subarray(top * w));
  const paint = v => { for (let y = 6; y < 16; y++) for (let x = 26; x < 40; x++) data[y * w + x] = v; };
  paint(ground * (C.STATIC_NEAR_RATIO + 0.05));
  const found = A.findDepthHazards({ data, width: w, height: h }, 32);
  assert(found.length === 1 && found[0].kind === "overhead" && found[0].distanceM <= C.STATIC_ALERT_DISTANCE_M);
  paint(ground * (C.STATIC_NEAR_RATIO - 0.1));
  eq(A.findDepthHazards({ data, width: w, height: h }, 32), []);
});
test("最近的物體優先，不是佔畫面最大的", () => {
  const engine = new AlertEngine(0);
  const bus = track({ trackId: 1, label: "公車", rawLabel: "bus", proximityLevel: "RED", occupancyRatio: 0.3, distanceM: 6, horizontalPosition: "right", box: [500, 100, 640, 400] });
  const person = track({ trackId: 2, proximityLevel: "RED", occupancyRatio: 0.1, distanceM: 0.8, box: [280, 0, 360, 480] });
  const u = engine.update([bus, person], 0, false, { frameWidth: 640 });
  eq(texts(u), ["正前方，行人很近"]);
  eq(u.beep, A.beepPattern("close"));
  assert(Math.abs(u.beepPan) < 0.5);
});
test("三級警示：注意 → 危險 → 停，警示音一級比一級急", () => {
  const engine = new AlertEngine(0);
  const hit = ttcSec => [track({ ttcSec, inCollisionZone: true })];
  const notice = engine.update(hit(2.8), 0, false);
  eq(notice.speech, [["注意，正前方行人", C.SPEECH_PRIORITY.notice]]); eq(notice.beep, A.beepPattern("far")); assert(notice.alarmOn.ttc);
  eq(texts(engine.update(hit(C.TTC_WARN_SEC + 0.1), 0.3, false)), []);
  eq(texts(engine.update(hit(C.TTC_WARN_SEC), 0.4, false)), [], "「注意」才剛開口，先讓它念完");
  // 方向已經念過：升級時只念一個詞，三級在一兩秒內接連發生，整句會互相打斷
  const danger = engine.update(hit(C.TTC_WARN_SEC), C.TTC_ESCALATE_MIN_GAP_SEC, false);
  eq(danger.speech, [["危險", C.SPEECH_PRIORITY.ttc]]); eq(danger.beep, A.beepPattern("near"));
  const urgent = engine.update(hit(C.TTC_URGENT_SEC), 1.2, false);
  eq(urgent.speech, [["停", C.SPEECH_PRIORITY.urgent]]); eq(urgent.beep, A.beepPattern("close"));
  eq(texts(engine.update(hit(1), 1.4, false)), []);
  // 一出現就已經很近：直接從那一級開始，要帶方向
  eq(texts(new AlertEngine(0).update(hit(2), 0, false)), ["危險，正前方行人"]);
  eq(texts(new AlertEngine(0).update(hit(1), 0, false)), ["停，正前方行人"]);
});
test("框的顏色跟語音同一套分級，沒有危險就是綠框", () => {
  const level = o => alertLevelOf(track(o));
  eq(level({}), "SAFE");
  eq(level({ ttcSec: 2.8 }), "SAFE", "沒有判定會撞上");
  eq(level({ ttcSec: 2.8, inCollisionZone: true }), "NOTICE");
  eq(level({ ttcSec: 2, inCollisionZone: true }), "DANGER");
  eq(level({ ttcSec: 1, inCollisionZone: true }), "STOP");
  eq(level({ proximityLevel: "RED" }), "DANGER", "擋在路上很近");
  eq(level({ proximityLevel: "RED", onCourse: false }), "SAFE", "從旁邊經過的不算");
  eq(Object.keys(C.ALERT_COLORS), ["SAFE", "NOTICE", "DANGER", "STOP"]);
  eq(C.ALERT_COLORS.SAFE, C.LEVEL_COLORS.GREEN);
});
test("判定閃爍不會一直喊危險", () => {
  const engine = new AlertEngine(0), hit = track({ ttcSec: 2.5, inCollisionZone: true }), spoken = [];
  for (let i = 0; i < 40; i++) spoken.push(...texts(engine.update(i % 2 === 0 ? [hit] : [], i * 0.25, false)));
  eq(spoken, ["注意，正前方行人"]);
});
test("不同警報不搶話、沒念到的不會被吃掉", () => {
  const engine = new AlertEngine(0);
  const p = track({ trackId: 1, ttcSec: 2.5, inCollisionZone: true, proximityLevel: "RED" });
  const q = track({ trackId: 2, proximityLevel: "RED", horizontalPosition: "left" });
  eq(texts(engine.update([p], 0, false)), ["注意，正前方行人"]);
  eq(texts(engine.update([p], 0.5, false)), []);
  eq(texts(engine.update([p, q], 0.6, false)), []);
  eq(texts(engine.update([p, q], C.ALARM_VOICE_GLOBAL_GAP_SEC + 0.1, false)), ["左前方，行人很近"]);
  const other = new AlertEngine(0);
  const near = track({ trackId: 1, proximityLevel: "RED" });
  const fast = track({ trackId: 2, label: "機車", rawLabel: "motorcycle", speedLevel: "fast", speedSource: "lateral", speedPctS: 90, ttcSec: 2 });
  eq(other.update([near, fast], 0, false, { staticHazards: [hazard()] }).speech.length, 1);
  assert(other.update([near, fast], C.ALARM_VOICE_MIN_GAP_SEC + 0.1, false, { staticHazards: [hazard()] }).speech.length);
});
test("真的警報過才念解除，只念一次，不搶話", () => {
  const engine = new AlertEngine(0), hit = [track({ ttcSec: 2, inCollisionZone: true })];
  for (const t of [0, 0.6, 1.2]) engine.update(hit, t, false);
  eq(texts(engine.update([], 2, false)), []);
  // 最後一次「警報還在」是 t=2，要再等 CLEAR_AFTER_SEC，閃爍時才不會一直解除又警報
  eq(texts(engine.update([], 2 + C.CLEAR_AFTER_SEC - 0.1, false)), []);
  const t = 2 + C.CLEAR_AFTER_SEC + 0.1;
  eq(texts(engine.update([], t, false)), [C.CLEAR_TEXT]);
  eq(texts(engine.update([], t + 1, false)), []);
  eq(texts(new AlertEngine(0).update([], 100, false)), []);
  // 一閃而過的警報（多半是誤判）不用特地說解除
  const brief = new AlertEngine(0);
  brief.update(hit, 0, false);
  for (let u = 0.5; u < 8; u += 0.5) eq(texts(brief.update([], u, false)), []);
});
test("目前狀況：最危險的先念、長度有限", () => {
  eq(sceneSummary([]), C.SCENE_EMPTY_TEXT);
  const far = track({ trackId: 1, label: "汽車", rawLabel: "car", distanceM: 8.2, collisionProbability: 5, horizontalPosition: "left" });
  const near = track({ trackId: 2, distanceM: 0.8, collisionProbability: 90, ttcSec: 1, inCollisionZone: true });
  eq(sceneSummary([far, near]), "偵測到 2 個物體。正前方行人，不到 1 公尺，可能撞上；左前方汽車，約 8 公尺。");
  const many = [0, 1, 2, 3, 4, 5].map(i => track({ trackId: i, distanceM: i + 1 }));
  const text = sceneSummary(many);
  assert(text.startsWith("偵測到 6 個物體。") && text.split("行人").length - 1 === C.SCENE_MAX_ITEMS);
  assert(text.endsWith(`另外還有 ${6 - C.SCENE_MAX_ITEMS} 個。`), text);
});
test("目前狀況：排序跟語音同一套分級，風險百分比只是顯示", () => {
  // 風險百分比很高、但沒有要撞上的（例如很大的框）排在真正會撞上的後面
  const big = track({ trackId: 1, distanceM: 3, collisionProbability: 95 });
  const hit = track({ trackId: 2, label: "腳踏車", rawLabel: "bicycle", distanceM: 6, collisionProbability: 40, ttcSec: 1.5, inCollisionZone: true });
  assert(sceneSummary([big, hit]).startsWith("偵測到 2 個物體。正前方腳踏車"), sceneSummary([big, hit]));
  eq(frameSummary([big, hit]).highest.label, "腳踏車");
});
test("說出口的距離：框高與深度圖不一致時不念公尺數", () => {
  eq(sceneSummary([track({ distanceM: 4.2, distanceAgrees: false })]), "偵測到 1 個物體。正前方行人。");
  // 4 公尺左右的行人：框高與深度圖一致才可以念
  const h = A.focalPx(640, 480) * C.CLASS_REAL_HEIGHT_CM.person / 100 / 4;
  const box = [300, 240 - h / 2, 300 + h / 3, 240 + h / 2];
  eq(A.distanceEstimates("person", box, 0.02, 0.6, 640, 480, 4.3)[3], true);
  eq(A.distanceEstimates("person", box, 0.02, 0.6, 640, 480, 8)[3], false);      // 深度圖說 8 公尺：差太多
  eq(A.distanceEstimates("person", box, 0.02, 0.6, 640, 480)[3], false);         // 沒有深度圖：只有一個來源
  eq(A.distanceEstimates("person", [280, 200, 360, 478], 0.01, 0.6, 640, 480, 1)[3], false); // 腳出畫面：框高不可信
});

// ---------- test_humane_voice.py：不嘮叨、不命令、不把系統的問題推給使用者，真正危險時又一定要出聲 ----------
function runFrames(engine, makeItems, seconds, { fps = 10, start = 0, ...opts } = {}) {
  const log = [];
  for (let i = 0; i < Math.round(seconds * fps); i++) {
    const t = start + i / fps, u = engine.update(makeItems(t), t, false, opts);
    log.push({ t, texts: texts(u), beep: u.beep });
  }
  return log;
}
const spokenAt = (log, needle) => log.filter(e => e.texts.some(x => x.includes(needle))).map(e => e.t);
const nearPerson = (distanceM = 0.9, trackId = 1, o = {}) => track({ trackId, proximityLevel: "RED", distanceM, ...o });
test("跟人說話、排隊：不會一直念，警示音 8 秒後停", () => {
  const log = runFrames(new AlertEngine(0), () => [nearPerson()], 120);
  const times = spokenAt(log, "很近");
  assert(times[0] < 0.2, "第一次要馬上說");
  assert(times.length <= C.ALARM_VOICE_MAX_SAYS, `兩分鐘念了 ${times.length} 次`);
  const gaps = times.slice(1).map((v, i) => v - times[i]);
  assert(gaps.every((g, i) => i === 0 || g >= gaps[i - 1] - 0.11), `間隔要愈來愈長：${gaps}`);
  assert(log[50].beep, "剛開始要有警示音");
  assert(log.slice(100).every(e => !e.beep), "持續 8 秒沒有更靠近就停");
});
test("又靠近了：警示音立刻恢復", () => {
  const engine = new AlertEngine(0);
  runFrames(engine, () => [nearPerson(1.5)], 20);
  assert(runFrames(engine, () => [nearPerson(1.0)], 3, { start: 20 })[0].beep);
});
test("新的人出現：警示音恢復，也會念出來", () => {
  const engine = new AlertEngine(0);
  runFrames(engine, () => [nearPerson()], 20);
  const log = runFrames(engine, () => [nearPerson(), nearPerson(1.2, 2)], 6, { start: 20 });
  assert(log[0].beep);
  assert(spokenAt(log, "很近").length, "新出現的人不能被沉默吃掉");
});
test("快撞上時，不會因為已經習慣而不出聲", () => {
  const engine = new AlertEngine(0);
  runFrames(engine, () => [nearPerson()], 20);
  const log = runFrames(engine, () => [nearPerson(0.9, 1, { ttcSec: 1, inCollisionZone: true })], 2, { start: 20 });
  assert(spokenAt(log, "停").length);
  assert(log.every(e => e.beep));
});
test("距離不明就不能判斷「沒有更靠近」，繼續警示", () => {
  const log = runFrames(new AlertEngine(0), () => [nearPerson(Infinity)], 30);
  assert(log.every(e => e.beep));
});
test("系統提醒只說明，不命令使用者", () => {
  const orders = /放慢|小心|留意|確認周遭|請回到畫面|請停下|找人協助/;
  for (const text of [C.LOW_FPS_TEXT, C.LOW_LIGHT_TEXT, C.CAMERA_BLOCKED_TEXT, C.RESUME_TEXT, C.CLEAR_TEXT,
                      C.SCENE_EMPTY_TEXT, C.STATIC_UNAVAILABLE_TEXT]) assert(!orders.test(text), text);
});
test("主程式沒有命令式的語音與橫幅", async () => {
  const page = await (await fetch("../js/app.js")).text();
  for (const line of page.split("\n")) {
    if (/say\(|setBanner|LOST_TEXT|speakSteps|steps\.push/.test(line)) {
      assert(!/小心|留意|確認周遭|請回到畫面|請停下|找人協助|放慢/.test(line), line);
    }
  }
});
test("夜間走路：十分鐘最多提三次光線不足", () => {
  const log = runFrames(new AlertEngine(0), () => [], 600, { brightness: 30 });
  assert(spokenAt(log, C.LOW_LIGHT_TEXT).length <= 3);
});
test("鏡頭被擋住：說清楚，愈說愈少，不混著說光線不足", () => {
  const log = runFrames(new AlertEngine(0), () => [], 600, { brightness: 3 });
  const times = spokenAt(log, C.CAMERA_BLOCKED_TEXT);
  assert(times.length && times[0] <= C.LOW_LIGHT_HOLD_SEC + 0.2 && times.length <= 6, String(times));
  eq(spokenAt(log, C.LOW_LIGHT_TEXT), []);
});
test("只有真的全黑才算被擋住", () => {
  const a = new AlertEngine(0);
  a.update([], 0, false, { brightness: 3 });
  assert(a.update([], C.LOW_LIGHT_HOLD_SEC + 0.1, false, { brightness: 3 }).cameraBlocked);
  const b = new AlertEngine(0);
  b.update([], 0, false, { brightness: 30 });
  assert(!b.update([], C.LOW_LIGHT_HOLD_SEC + 0.1, false, { brightness: 30 }).cameraBlocked);
});
test("判定閃爍時不會一直解除又警報", () => {
  const log = runFrames(new AlertEngine(0), t => (Math.floor(t / 3) % 2 === 0 ? [nearPerson()] : []), 60);
  assert(spokenAt(log, C.CLEAR_TEXT).length <= 11);
});
test("路上不合理的東西不偵測，擋路的東西一律說障礙物", () => {
  eq(COCO_NAMES.length, 80);
  const names = new Set(targetClassIds().values());
  for (const name of ["toilet", "bed", "couch", "airplane", "boat", "bird", "backpack", "cell phone", "clock", "sheep", "elephant", "tv", "train", "stop sign"]) assert(!names.has(name), name);
  for (const name of ["person", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "chair", "bench", "fire hydrant"]) assert(names.has(name), name);
  for (const name of ["chair", "bench", "dining table", "potted plant"]) eq(classLabel(name), "障礙物");
  eq(classLabel("person"), "行人"); eq(classLabel("motorcycle"), "機車"); eq(classLabel("dog"), "狗");
  // 念出來的都是中文
  for (const name of names) assert(/[\u4e00-\u9fff]/.test(classLabel(name)), name);
});
test("偵測變慢：持續才說，五分鐘最多一次", () => {
  const engine = new AlertEngine(), spoken = [];
  for (let t = 0; t < 300; t += 1) spoken.push(...texts(engine.update([], t, false)));
  eq(spoken.filter(x => x === C.LOW_FPS_TEXT).length, 1);
  const quick = new AlertEngine();
  for (let t = 0; t < C.LOW_FPS_VOICE_AFTER_SEC; t += 1) eq(texts(quick.update([], t, false)), [], `第 ${t} 秒不該開口`);
});

// 假的 YOLO：行人依呼叫次數變大，用來驗證偵測器的時間序列（不需要真實模型）
class FakeYolo {
  constructor(heightOf) { this.heightOf = heightOf; this.calls = 0; this.backend = "fake"; }
  async detect() {
    const h = this.heightOf(this.calls++);
    return [{ box: [Math.round(320 - h * 0.2), Math.round(240 - h / 2), Math.round(320 + h * 0.2), Math.round(240 + h / 2)],
              score: 0.9, rawLabel: "person" }];
  }
  buildMask(det) {
    const [x1, y1, x2, y2] = det.box;
    return { data: new Uint8Array(1).fill(1), gw: 1, gh: 1, x: x1, y: y1, cell: 1, area: (x2 - x1) * (y2 - y1) * 0.6 };
  }
}
function fakeFrame(w = 64, h = 48, blank = false) {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) { const v = blank ? 0 : (i * 7919) % 255; data[i * 4] = data[i * 4 + 1] = data[i * 4 + 2] = v; data[i * 4 + 3] = 255; }
  return { canvas: null, imageData: { data }, width: w, height: h };
}
// 偵測器用 640×480 的座標算，假畫面也要同尺寸（亮度內容用小圖放大太慢，直接產生）
const scene = fakeFrame(640, 480), dark = fakeFrame(640, 480, true);
async function runDetector(frames, fps, heightOf) {
  const yolo = new FakeYolo(heightOf), det = new HazardDetector(yolo, null), results = [];
  for (let i = 0; i < frames; i++) results.push(await det.process(scene, (i + 1) / fps));
  return { yolo, results };
}
test("預測幀不算框高樣本：TTC 貼近真實值", async () => {
  const interval = C.DETECTION_INTERVAL;
  C.DETECTION_INTERVAL = 3;
  try { await predictedFramesAreNotSamples(); } finally { C.DETECTION_INTERVAL = interval; }
});
test("手機轉走了：暫留的物體不會發出新警報", () => {
  const engine = new AlertEngine(0);
  const ghost = track({ isPredicted: true, ttcSec: 1, inCollisionZone: true, proximityLevel: "RED", distanceM: 0.8 });
  const u = engine.update([ghost], 0, false);
  eq(u.speech, []);
  eq(u.beep, null);
});
async function predictedFramesAreNotSamples() {
  const { yolo, results } = await runDetector(60, 30, n => 1190 / (10 - 1.5 * n / 10));
  eq(yolo.calls, 21);
  for (const tracks of results.slice(-15)) {
    const tr = tracks[0], expected = 1190 / (tr.box[3] - tr.box[1]) / 1.5;
    assert(Math.abs(tr.ttcSec - expected) < 0.3, `TTC ${tr.ttcSec}，應約 ${expected}`);
  }
}
test("慢手機每次都偵測，全黑幀不送進模型", async () => {
  const { yolo } = await runDetector(20, 3, n => 150 + n * 5);
  assert(yolo.calls >= 19, `只偵測 ${yolo.calls} 次`);
  const fake = new FakeYolo(() => 200), det = new HazardDetector(fake, null);
  await det.process(scene, 0.1);
  const calls = fake.calls;
  const held = await det.process(dark, 0.2);
  assert(fake.calls === calls && held.length === 1 && held[0].isPredicted);
  eq(await det.process(dark, 0.1 + C.TRACK_LOST_HOLD_SEC + 0.1), []);
});
// 假的多人 YOLO：boxes(n) 回傳這一次的所有框
class FakeCrowd extends FakeYolo {
  constructor(boxes) { super(() => 0); this.boxes = boxes; }
  async detect() { return this.boxes(this.calls++).map(box => ({ box, score: 0.9, rawLabel: "person" })); }
}
const anyDanger = tracks => tracks.some(tr => Number.isFinite(tr.ttcSec) && tr.ttcSec <= C.TTC_DANGER_SEC && tr.inCollisionZone);
test("人多：追蹤換人造成框高跳變，不算靠近", async () => {
  // 同一個追蹤編號的框突然變兩倍大（換成比較近的人），之後大小不變
  const det = new HazardDetector(new FakeCrowd(n => [[280, 150, 360, n < 15 ? 330 : 480]]), null);
  for (let i = 0; i < 40; i++) {
    const tracks = await det.process(scene, (i + 1) / 10);
    assert(!anyDanger(tracks), `第 ${i} 幀誤判危險：TTC ${tracks[0]?.ttcSec}`);
  }
});
test("人多：後面的人被前面的人慢慢露出來，不算靠近", async () => {
  // 站在遠處的人（框上緣固定），被前面走過的人擋住；擋住的部分變少時框變大
  const det = new HazardDetector(new FakeCrowd(n => {
    const far = [300, 150, 360, Math.min(260 + n * 6, 330)];
    const front = [260, 180, 420, 470];
    return [far, front];
  }), null);
  for (let i = 0; i < 30; i++) {
    const tracks = await det.process(scene, (i + 1) / 10);
    const behind = tracks.find(tr => tr.box[3] < 400);
    if (behind) assert(!(Number.isFinite(behind.ttcSec) && behind.ttcSec <= C.TTC_DANGER_SEC), `被擋住的人誤判 TTC ${behind.ttcSec}`);
  }
});
test("人多：站在最前面、真的走過來的人照樣要報", async () => {
  // 後面有別人，但最前面的人正面走來：不能因為有重疊就不報
  const det = new HazardDetector(new FakeCrowd(n => {
    const h = 1190 / Math.max(0.8, 4 - 0.21 * n);
    return [[300, 120, 360, 300], [Math.round(320 - h * 0.2), Math.round(240 - h / 3), Math.round(320 + h * 0.2), Math.round(240 + h * 2 / 3)]];
  }), null);
  let hit = false;
  for (let i = 0; i < 38; i++) if (anyDanger(await det.process(scene, (i + 1) / 10))) hit = true;
  assert(hit, "真的走過來的人要判定會撞上");
});
test("誤判：天空裡的腳踏車、極小的框不算", async () => {
  const run = async (box, rawLabel, score = 0.9) => {
    const yolo = new FakeCrowd(() => []);
    yolo.detect = async () => [{ box, score, rawLabel }];
    const det = new HazardDetector(yolo, null);
    let tracks = [];
    for (let i = 0; i < 12; i++) tracks = await det.process(scene, (i + 1) / 10);
    return tracks.length;
  };
  eq(await run([200, 10, 300, 100], "bicycle"), 0, "底邊在天上的腳踏車");
  eq(await run([300, 300, 310, 310], "person"), 0, "只有 10 像素的人");
  eq(await run([200, 200, 300, 400], "bicycle"), 1, "地上的腳踏車");
});
test("誤判：低信心要連續看到才算，一閃而過不算", async () => {
  const stable = new FakeCrowd(() => []);
  stable.detect = async () => [{ box: [200, 200, 300, 400], score: 0.5, rawLabel: "person" }];
  const det = new HazardDetector(stable, null);
  const counts = [];
  for (let i = 0; i < 15; i++) counts.push((await det.process(scene, (i + 1) / 10)).length);
  eq(counts[0], 0, "第一次看到不算");
  eq(counts.at(-1), 1, "連續看到就算");
  const flicker = new FakeCrowd(() => []);
  flicker.detect = async function () { return this.calls++ % 2 === 0 ? [{ box: [200, 200, 300, 400], score: 0.5, rawLabel: "person" }] : []; };
  const det2 = new HazardDetector(flicker, null);
  for (let i = 0; i < 20; i++) eq((await det2.process(scene, (i + 1) / 10)).length, 0, "時有時無的雜訊不算");
  const low = new FakeCrowd(() => []);
  low.detect = async () => [{ box: [200, 200, 300, 400], score: 0.30, rawLabel: "bicycle" }];
  const det3 = new HazardDetector(low, null);
  let tracks = [];
  for (let i = 0; i < 15; i++) tracks = await det3.process(scene, (i + 1) / 10);
  eq(tracks.length, 0, "信心太低不算");
});
test("鏡頭被擋住：不送深度模型，也不會說頭上有障礙", async () => {
  let submitted = 0, result = null;
  const depth = { available: true, submit() { submitted++; return true; }, latest() { return result; } };
  const det = new HazardDetector(new FakeYolo(() => 200), depth);
  det.staticState.set("overhead", { hits: 3, confirmed: true, lastSeen: 0, hazard: hazard() });
  result = { ts: 0.1, disp: { data: new Float32Array(4).fill(9), width: 2, height: 2 } };
  await det.process(dark, 0.1);
  eq(submitted, 0);
  eq(det.staticHazards, [], "全黑畫面不能留著舊的障礙警報");
});
test("面積真的大幅變化時，幾幀後就接受，不會永遠凍結", async () => {
  const det = new HazardDetector(new FakeYolo(n => (n < 8 ? 100 : 300)), null);
  let tracks;
  for (let i = 0; i < 20; i++) tracks = await det.process(scene, (i + 1) / 10);
  assert(tracks[0].occupancyRatio > 0.05, `面積比例 ${tracks[0].occupancyRatio}`);
});
test("暫留不能把一個假 TTC 倒數成「停」：之後量到框沒在長大就放掉", async () => {
  // 模擬裡「往前走遠」的誤報：換了追蹤編號，前三個框剛好抖成在長大（161→180→181），之後框高都沒變
  const hs = [161, 180, 181, 174, 170, 181, 176, 178, 173, 179, 175, 177, 172, 178, 176];
  const worst = async release => {
    const saved = C.TTC_HOLD_RELEASE_ON_CONTRADICTION;
    C.TTC_HOLD_RELEASE_ON_CONTRADICTION = release;
    try {
      const det = new HazardDetector(new FakeYolo(n => hs[Math.min(n, hs.length - 1)]), null);
      let top = "SAFE";
      for (let i = 0; i < hs.length; i++) for (const tr of await det.process(scene, (i + 1) / 10)) {
        const lv = alertLevelOf(tr);
        if (["NOTICE", "DANGER", "STOP"].indexOf(lv) > ["NOTICE", "DANGER", "STOP"].indexOf(top)) top = lv;
      }
      return top;
    } finally { C.TTC_HOLD_RELEASE_ON_CONTRADICTION = saved; }
  };
  const [before, after] = [await worst(false), await worst(true)];
  assert(before === "DANGER" || before === "STOP", `（對照）沒放掉暫留時會誤報，實際 ${before}`);
  assert(after !== "DANGER" && after !== "STOP", `放掉暫留後不該喊危險／停，實際 ${after}`);
});
// 下面幾個回歸測試的錯誤，是在實拍校正之前的模擬世界裡用固定亂數重現的：鏡頭焦距 700（比 iPhone 實際的窄）、
// 框的雜訊是猜的（比實拍大約 2 倍）、畫面是橫的 640×480（手機其實直拿）、頭在畫面外時框上緣還是頭頂。
// 對照組要在同樣的世界才重現得出來，所以換回去跑
const OLD_NOISE = { edgePx: 1.5, edgeRatio: 0.02, footRatio: 0.02, dropout: 0.05, glitch: 0.02 };
const OLD_STRESS_NOISE = { edgePx: 3, edgeRatio: 0.04, footRatio: 0.04, dropout: 0.1, glitch: 0.05, pitchDeg: 5 };
const oldCamera = fn => async () => {
  const { NOISE, FRAME } = await import("./sim.js");
  const [saved, savedNoise, savedFrame] = [C.CAMERA_FOCAL_LENGTH_PX, { ...NOISE }, { ...FRAME }];
  C.CAMERA_FOCAL_LENGTH_PX = 700;
  Object.assign(NOISE, OLD_NOISE);
  Object.assign(FRAME, { w: 640, h: 480, headOutShoulder: false });
  try { await fn(); } finally { C.CAMERA_FOCAL_LENGTH_PX = saved; Object.assign(NOISE, savedNoise); Object.assign(FRAME, savedFrame); }
};
test("剛出現的近距離物體：一次雜訊 TTC 加一幀暫留，不能湊成兩次確認就喊「停」", oldCamera(async () => {
  // 模擬裡「往前走遠」剩下的誤報（tests/sim.js 固定亂數種子重現）：4 m 處的人一出現，框在畫面下緣切進切出，
  // 第三幀量到假 TTC，下一幀暫留，原本就湊滿兩次確認
  const { SCENARIOS, runOnce } = await import("./sim.js");
  const away = SCENARIOS.find(s => s.name === "往前走遠");
  const danger = async on => {
    const saved = C.ZONE_HITS_MEASURED_ONLY;
    C.ZONE_HITS_MEASURED_ONLY = on;
    try { return (await runOnce(away, 10, 28010)).first.DANGER; } finally { C.ZONE_HITS_MEASURED_ONLY = saved; }
  };
  const [before, after] = [await danger(false), await danger(true)];
  assert(before != null, "（對照）暫留幀也算確認時會誤報");
  assert(after == null, `只算真的量到的幀後不該喊危險／停，實際第 ${after?.toFixed(2)} 秒喊了`);
}));
test("斜向切入的人在畫面邊緣、框被切掉一邊：用沒切到的那邊推回中心，不能漏報", oldCamera(async () => {
  // tests/sim.js 固定亂數重現：每秒 4 幀，斜向走來的人一直在畫面左緣，原本整段都沒喊
  const { SCENARIOS, runOnce } = await import("./sim.js");
  const oblique = SCENARIOS.find(s => s.name === "斜向切入、會撞上");
  const saved = [C.SI_SIDE_CUT_CORRECT, C.SI_HOLD_WHEN_SIDE_CUT];
  try {
    // 對照組兩個側邊處理都關：只關推回中心時，SI_HOLD_WHEN_SIDE_CUT 也會把它救回來
    [C.SI_SIDE_CUT_CORRECT, C.SI_HOLD_WHEN_SIDE_CUT] = [false, false];
    assert((await runOnce(oblique, 4, 12004)).first.DANGER == null, "（對照）不修正時會漏報");
    C.SI_SIDE_CUT_CORRECT = true;
    assert((await runOnce(oblique, 4, 12004)).first.DANGER != null, "修正後要喊危險");
  } finally { [C.SI_SIDE_CUT_CORRECT, C.SI_HOLD_WHEN_SIDE_CUT] = saved; }
}));
test("斜向切入、框只被一側切到：已判定會撞上就不被殘缺框的單幀落點推翻（SI_HOLD_WHEN_SIDE_CUT）", async () => {
  // tests/sim.js 固定亂數重現：每秒 4 幀時落點 −0.01 → 0.72 → −0.25 → −0.96 m 亂跳，「危險」只提前 0.77 秒
  const { SCENARIOS, runOnce } = await import("./sim.js");
  const oblique = SCENARIOS.find(s => s.name === "斜向切入、會撞上");
  const lead = async () => { const r = await runOnce(oblique, 4, 8004); return r.first.DANGER == null ? 0 : r.tc - r.first.DANGER; };
  const saved = C.SI_HOLD_WHEN_SIDE_CUT;
  try {
    C.SI_HOLD_WHEN_SIDE_CUT = false;
    const before = await lead();
    assert(before < C.TTC_URGENT_SEC - 0.3, `（對照）關掉時不及時，實際提前 ${before.toFixed(2)} 秒`);
    C.SI_HOLD_WHEN_SIDE_CUT = true;
    const after = await lead();
    assert(after >= C.TTC_URGENT_SEC - 0.3, `打開後要在 1.5 秒前喊，實際 ${after.toFixed(2)} 秒`);
  } finally { C.SI_HOLD_WHEN_SIDE_CUT = saved; }
});
test("走過來停在面前 2.5 m（腳已出畫面）：停下後 1 秒內不再喊危險／停", async () => {
  // tests/sim.js 固定亂數重現：腳被切掉時暫留原本不會被「沒在靠近」放掉，雜訊 TTC 倒數到又喊「停」，整段沒停過
  const { EXTRA, runOnce } = await import("./sim.js");
  const s = EXTRA.find(x => x.stopZ === 2.5), stopT = (s.z0 - s.stopZ) / 1.4;
  const orig = HazardDetector.prototype.process;
  let last = null;
  HazardDetector.prototype.process = async function (f, t, g) {
    const r = await orig.call(this, f, t, g);
    if (r.some(tr => ["DANGER", "STOP"].includes(alertLevelOf(tr)))) last = t;
    return r;
  };
  try { await runOnce(s, 4, 9004); } finally { HazardDetector.prototype.process = orig; }
  assert(last != null && last - stopT < 1, `停下後還喊到第 ${(last - stopT).toFixed(2)} 秒`);
});
test("錯身 0.9 m：x/h 說會錯開時，腳底向量不能把它推翻成會撞上", oldCamera(async () => {
  const { SCENARIOS, runOnce } = await import("./sim.js");
  const pass = SCENARIOS.find(s => s.name === "錯身而過 0.9 m");
  const saved = C.SI_VETOES_GROUND;
  try {
    C.SI_VETOES_GROUND = false;
    assert((await runOnce(pass, 7, 32007)).first.DANGER != null, "（對照）腳底向量推翻時會誤報");
    C.SI_VETOES_GROUND = true;
    assert((await runOnce(pass, 7, 32007)).first.DANGER == null, "x/h 否決後不該誤報");
  } finally { C.SI_VETOES_GROUND = saved; }
}));
test("路邊站著的人 1.3 m：框貼著右邊而且正往外移（走出畫面），不能新判會撞上", oldCamera(async () => {
  // tests/sim.js 固定亂數重現：經過時人從右下角走出畫面，推回的中心被切短的高度拉向中間，x/h 一幀跳進半徑
  const { SCENARIOS, runOnce } = await import("./sim.js");
  const road = SCENARIOS.find(s => s.name === "路邊站著的人 1.3 m");
  const saved = C.SI_EXIT_VETO;
  try {
    C.SI_EXIT_VETO = false;
    assert((await runOnce(road, 10, 22010)).first.DANGER != null, "（對照）沒有走出畫面的判斷時會誤報");
    C.SI_EXIT_VETO = true;
    assert((await runOnce(road, 10, 22010)).first.DANGER == null, "走出畫面的人不該誤報");
  } finally { C.SI_EXIT_VETO = saved; }
}));
test("腳出畫面、腳底向量照最後的 TTC 倒數時，框高算出比較晚的 TTC 不能讓「停」掉下來（GROUND_HOLD_KEEPS_SHORTER）", oldCamera(async () => {
  // 實拍 IMG_4571 7.70 秒：倒數 0.78 秒被框高的 2.84 秒取代。模擬固定亂數重現同樣的情況
  const { SCENARIOS, runOnce } = await import("./sim.js");
  const s = SCENARIOS.find(x => x.name === "路上站著的人");
  const drops = (tr, tc) => tr.filter((b, i) => i && tr[i - 1].id === b.id && b.t < tc - 0.3
    && tr[i - 1].ttcSource === "ground" && tr[i - 1].heldTtc <= C.TTC_URGENT_SEC && b.heldTtc > C.TTC_URGENT_SEC).length;
  const saved = [C.GROUND_HOLD_KEEPS_SHORTER, C.DEBUG_TTC_TRACE];
  try {
    C.DEBUG_TTC_TRACE = true;
    for (const on of [false, true]) {
      C.GROUND_HOLD_KEEPS_SHORTER = on; globalThis.__ttcTrace = [];
      const { tc } = await runOnce(s, 10, 23010);
      const n = drops(globalThis.__ttcTrace, tc);
      if (on) eq(n, 0); else assert(n > 0, "（對照）不保留倒數時「停」會掉下來");
    }
  } finally { [C.GROUND_HOLD_KEEPS_SHORTER, C.DEBUG_TTC_TRACE] = saved; globalThis.__ttcTrace = undefined; }
}));
test("exitingFrame：內側邊往外移才算走出畫面；框變大（內側邊往中間長）不算", () => {
  const mk = (x1s, x2) => x1s.map((x1, i) => [i * 0.1, (x1 + x2) / 2, 0, 300, x2 - x1]);
  assert(A.exitingFrame(mk([560, 570, 580, 590, 600], 640), "right", 0.4), "內側邊每秒往右 100 px");
  assert(!A.exitingFrame(mk([600, 590, 580, 570, 560], 640), "right", 0.4), "框往中間長（斜向來人）不算");
});
test("壓力雜訊錯身 0.9 m：不顯著的 x/h 斜率往 0 收，外推不再亂跳進半徑", oldCamera(async () => {
  const { SCENARIOS, NOISE, runOnce } = await import("./sim.js");
  const pass = SCENARIOS.find(s => s.name === "錯身而過 0.9 m");
  const [savedZ, savedNoise] = [C.SI_SLOPE_SHRINK_Z, { ...NOISE }];
  try {
    Object.assign(NOISE, OLD_STRESS_NOISE);
    C.SI_SLOPE_SHRINK_Z = 0;
    assert((await runOnce(pass, 7, 26007)).first.DANGER != null, "（對照）不收斜率時會誤報");
    C.SI_SLOPE_SHRINK_Z = 1.5;
    assert((await runOnce(pass, 7, 26007)).first.DANGER == null, "收斜率後不該誤報");
  } finally { C.SI_SLOPE_SHRINK_Z = savedZ; Object.assign(NOISE, savedNoise); }
}));
test("模擬實驗：消融與排列組合的每個開關都存在，而且真的改到預設值", async () => {
  // 打錯字或設定改名時 evaluate 只會多塞一個沒人讀的值，那一列會悄悄跟「完整」一樣
  const { ABLATIONS, FACTORS } = await import("./sim.js");
  for (const [name, set] of [...ABLATIONS, ...FACTORS.flatMap(([, levels]) => levels)])
    for (const key of Object.keys(set)) assert(key in C, `「${name}」的開關 ${key} 不在設定裡`);
  // 消融每一列（基準除外）都要真的關掉東西；排列組合有些水準本來就是預設值（例如「相對門檻」）
  for (const [name, set] of ABLATIONS.slice(1))
    assert(Object.entries(set).some(([k, v]) => C[k] !== v), `「${name}」跟預設一樣，等於沒關`);
});
test("shrinkSlope：雜訊裡的小斜率收到 0，明顯的斜率幾乎不動", () => {
  const noise = [0.05, -0.04, 0.03, -0.05, 0.04, -0.03, 0.05, -0.04];
  const flat = noise.map((e, i) => [i * 0.1, 0.5 + e]);
  assert(A.shrinkSlope(flat, 0.02, 0.5, 0.7, 1.5) === 0, "不顯著的斜率應收成 0");
  const steep = noise.map((e, i) => [i * 0.1, 0.5 - 0.3 * i * 0.1 + e]);
  const k = A.shrinkSlope(steep, -0.3, 0.5 - 0.3 * 0.7, 0.7, 1.5) / -0.3;
  assert(k > 0.7 && k <= 1, `明顯的斜率不該被收太多（剩 ${k.toFixed(2)}）`);
  assert(A.shrinkSlope(flat, 0.02, 0.5, 0.7, 0) === 0.02, "z = 0 時不收");
  assert(A.shrinkSlope(flat.slice(0, 3), 0.02, 0.5, 0.2, 1.5) === 0.02, "只有 3 個點時判斷不了，照原樣用");
});
test("錯身 0.9 m：落點的橫向擬合用較長的時間窗，外推不再亂跳進半徑", oldCamera(async () => {
  // tests/sim.js 固定亂數重現：1 秒時間窗外推的落點在 0.5～1.2 m 間跳，半徑 0.6 m，會誤報；1.5 秒就穩了
  const { SCENARIOS, runOnce } = await import("./sim.js");
  const pass = SCENARIOS.find(s => s.name === "錯身而過 0.9 m");
  const [saved, savedZ] = [C.SI_WINDOW_SEC, C.SI_SLOPE_SHRINK_Z];
  try {
    C.SI_SLOPE_SHRINK_Z = 0;   // 只看時間窗本身的效果（收斜率也會壓掉這兩個誤報）
    for (const seed of [21010, 22010]) {
      C.SI_WINDOW_SEC = 1.0;
      assert((await runOnce(pass, 10, seed)).first.DANGER != null, `（對照）1 秒時間窗會誤報（種子 ${seed}）`);
      C.SI_WINDOW_SEC = saved;
      const at = (await runOnce(pass, 10, seed)).first.DANGER;
      assert(at == null, `預設時間窗不該誤報，實際第 ${at?.toFixed(2)} 秒喊了（種子 ${seed}）`);
    }
  } finally { C.SI_WINDOW_SEC = saved; C.SI_SLOPE_SHRINK_Z = savedZ; }
}));
test("TTC 短暫中斷時「會撞上」也跟著暫留", async () => {
  const det = new HazardDetector(new FakeYolo(n => 1190 / (6 - 0.15 * Math.min(n, 13))), null);
  const states = [];
  for (let i = 0; i < 30; i++) {
    const [tr] = await det.process(scene, (i + 1) / 10);
    if (tr && Number.isFinite(tr.ttcSec) && tr.ttcSec < C.TTC_MAX_CLAMP_SEC) states.push(tr.inCollisionZone);
  }
  // 一開始要連續一段時間（ZONE_CONFIRM_SEC，每秒 10 幀約 3 次）都判定會撞上才算；算數之後就不能再一閃一閃
  const from = states.indexOf(true);
  assert(from >= 0 && from <= Math.round(C.ZONE_CONFIRM_SEC * 10) + 1 && states.slice(from).every(Boolean), JSON.stringify(states));
});
test("確認時間以秒計：每秒 4 幀時不會比每秒 10 幀晚很多才喊", async () => {
  // 同一個等速靠近的物體，分別用每秒 10 幀與 4 幀跑，記下第一次「在路徑上」的時間
  const firstZone = async fps => {
    const det = new HazardDetector(new FakeYolo(n => 1190 / (6 - (0.15 * 10 / fps) * n)), null);
    for (let i = 0; i < 12 * fps / 10 + 30; i++) {
      const [tr] = await det.process(scene, (i + 1) / fps);
      if (tr?.inCollisionZone) return (i + 1) / fps;
    }
    return Infinity;
  };
  const t10 = await firstZone(10), t4 = await firstZone(4);
  assert(Number.isFinite(t10) && Number.isFinite(t4), `${t10} ${t4}`);
  assert(t4 - t10 <= 0.5, `每秒 4 幀晚了 ${(t4 - t10).toFixed(2)} 秒（10 幀：${t10}、4 幀：${t4}）`);
});
test("遠離的物體不在路徑上，靜止擋路的在", async () => {
  assert(!(await runDetector(45, 30, n => 300 - n * 4)).results.at(-1)[0].onCourse);
  assert((await runDetector(45, 30, () => 300)).results.at(-1)[0].onCourse);
  assert((await runDetector(45, 30, n => 420 - n * 0.67)).results.at(-1)[0].onCourse);  // 大框的小抖動不是遠離
});

test("人近到上下都超出畫面：TTC 繼續倒數，升得上「停」", async () => {
  // 框高固定後就量不到靠近速度了，但人還在走過來
  const clippedHeight = n => (n < 12 ? 1190 / (4 - 0.21 * n) : 2000);
  const yolo = new FakeYolo(clippedHeight);
  yolo.detect = async function () {
    const hh = clippedHeight(this.calls++), half = Math.min(hh / 2, 240), wide = Math.min(hh * 0.2, 150);
    return [{ box: [Math.round(320 - wide), Math.round(240 - half), Math.round(320 + wide), Math.round(240 + half)], score: 0.9, rawLabel: "person" }];
  };
  const det = new HazardDetector(yolo, null), ttcs = [];
  for (let i = 0; i < 30; i++) {
    const [tr] = await det.process(scene, (i + 1) / 10);
    if (tr) ttcs.push(tr.ttcSec);
  }
  const finite = ttcs.filter(Number.isFinite);
  assert(finite.length && finite.at(-1) <= C.TTC_URGENT_SEC, `最後的 TTC 應該倒數到「停」的範圍，實際 ${ttcs.slice(-6)}`);
  const late = ttcs.slice(-8).filter(Number.isFinite);
  assert(late.every((v, i) => i === 0 || v <= late[i - 1] + 1e-6), `要一路往下：${late}`);
});

// ---------- 腳底向量：斜向走來、交錯而來的行人 ----------
// 依針孔幾何把地面上的人（橫向 x、前方 z 公尺）畫成框；鏡頭高 1.2 m、人高 1.7 m、焦距用設定值
// tilt：手機沒拿水平時，整個畫面上下偏移幾像素（正值 = 鏡頭朝上，畫面內容往下移）
function personBox(x, z, tilt = 0) {
  const height = C.CAMERA_FOCAL_LENGTH_PX * 1.7 / z, footX = 320 + C.CAMERA_FOCAL_LENGTH_PX * x / z, footY = 240 + tilt + C.CAMERA_FOCAL_LENGTH_PX * 1.2 / z;
  return [footX - height * 0.175, footY - height, footX + height * 0.175, footY].map(Math.round);
}
// path(t) 回傳 [x, z]；回傳每一幀的追蹤結果（每秒 10 幀）
async function walk(path, seconds, tilt = 0) {
  const yolo = new FakeCrowd(n => { const [x, z] = path(n / 10); return z > 0.4 ? [personBox(x, z, tilt)] : []; });
  const det = new HazardDetector(yolo, null), frames = [];
  for (let i = 0; i < seconds * 10; i++) frames.push(await det.process(scene, (i + 1) / 10));
  return frames;
}
test("腳底向量：落地點換算到地面、速度向量指向使用者就是會撞上", () => {
  const [x, z] = A.groundPoint(C.CAMERA_FOCAL_LENGTH_PX * 2 / 6, C.CAMERA_FOCAL_LENGTH_PX * 1.2 / 6, 640, 480);
  close(x, 2); close(z, 6);
  eq(A.groundPoint(100, C.GROUND_MIN_BELOW_PX * A.focalScale() - 1, 640, 480), null, "太接近地平線不換算");
  const samples = (p0, v) => [...Array(6).keys()].map(i => [i * 0.1, p0[0] + v[0] * i * 0.1, p0[1] + v[1] * i * 0.1]);
  const toward = A.groundApproach(samples([2, 6], [-0.5, -1.5]));
  close(toward.ttc, 3.5, 1e-6); assert(toward.missM < 1e-6);
  const passing = A.groundApproach(samples([1, 6], [0, -2.5]));
  close(passing.missM, 1, 1e-6);
  eq(A.groundApproach(samples([2, 6], [0.5, 1])).ttc, Infinity, "遠離");
  eq(A.groundApproach(samples([0, 3], [0, 0])).ttc, Infinity, "沒在動");
  eq(A.groundApproach(samples([2, 6], [-0.5, -1.5]).slice(0, C.GROUND_MIN_SAMPLES - 1)), null, "樣本不夠");
});
test("腳底向量：斜向走來的人方位不變，畫面外推會漏掉，腳底向量抓得到", oldCamera(async () => {
  // 從右前方 2 m、前方 6 m 朝使用者直直走來，4 秒後撞上：在畫面上的左右位置完全不動
  const toward = t => [2 * (1 - t / 4), 6 * (1 - t / 4)];
  const [enabled, scaleInvariant] = [C.GROUND_VECTOR_ENABLED, C.LANDING_SCALE_INVARIANT];
  C.GROUND_VECTOR_ENABLED = false;
  let old, ratioOnly;
  try {
    C.LANDING_SCALE_INVARIANT = false;
    old = await walk(toward, 3.5);
    C.LANDING_SCALE_INVARIANT = true;
    ratioOnly = await walk(toward, 3.5);
  } finally { [C.GROUND_VECTOR_ENABLED, C.LANDING_SCALE_INVARIANT] = [enabled, scaleInvariant]; }
  const oldFirst = old.findIndex(anyDanger);
  assert(oldFirst < 0 || 4 - oldFirst / 10 < 1.5, `（對照）只靠畫面像素外推時，要到剩不到 1.5 秒才發現，實際第 ${oldFirst} 幀`);
  // 議會二：x/h（= 橫向距離 ÷ 身高）外推到撞上那一刻接近 0，不用腳底向量也能及早發現
  const ratioFirst = ratioOnly.findIndex(anyDanger);
  assert(ratioFirst >= 0 && 4 - ratioFirst / 10 >= 1.5, `x/h 落點要在撞上前 1.5 秒以上發現，實際第 ${ratioFirst} 幀`);
  const frames = await walk(toward, 3.5);
  const first = frames.findIndex(anyDanger);
  assert(first >= 0, "腳底向量要判定會撞上");
  const truth = 4 - first / 10, tr = frames[first][0];
  assert(truth >= 2.5, `要在 TTC 約 3 秒時就判定，實際離撞上剩 ${truth.toFixed(1)} 秒`);
  assert(Math.abs(tr.ttcSec - truth) < 0.4, `TTC ${tr.ttcSec}，應約 ${truth}`);
  eq(tr.ttcSource, "ground");
  // 走近到腳出了畫面之後繼續倒數，升得上「停」
  const urgent = frames.findIndex(f => f.some(t => t.inCollisionZone && t.ttcSec <= C.TTC_URGENT_SEC));
  assert(urgent > first, "腳出畫面後要繼續倒數到「停」");
  for (const f of frames.slice(first, urgent + 1)) assert(anyDanger(f), "中途不能解除");
}));
test("腳底向量：錯身而過、遠處橫越、站在旁邊的人不算", async () => {
  const quiet = async (name, path, seconds) => {
    const frames = await walk(path, seconds), bad = frames.findIndex(anyDanger);
    assert(bad < 0, `${name}：第 ${bad} 幀誤判會撞上（TTC ${frames[bad]?.[0]?.ttcSec}）`);
  };
  await quiet("錯身", t => [1.1, 9 - 2.5 * t], 3);                  // 對向走來，橫向隔 1.1 公尺
  await quiet("遠處橫越", t => [2 - 1.4 * t, 6], 3);                // 在 6 公尺外從右走到左
  await quiet("站在旁邊", t => [1.2, 8 - 1.2 * t], 4);              // 使用者往前走，對方站著不動
  await quiet("斜向走遠", t => [0.5 + 0.5 * t, 4 + 0.8 * t], 3);
});
test("腳底向量：手機朝上或朝下拿幾度，結果一樣", async () => {
  // 60 像素約 5 度。整個身體都看得到時用框高當尺，不必假設地平線在畫面正中央
  const [x, z] = A.groundPointByHeight(C.CAMERA_FOCAL_LENGTH_PX * 2 / 6, C.CAMERA_FOCAL_LENGTH_PX * 1.7 / 6, "person", 640, 480);
  close(x, 2); close(z, 6);
  eq(A.groundPointByHeight(100, 200, "chair", 640, 480), null, "不知道實際高度的類別不用這個算法");
  for (const tilt of [-60, 60]) {
    const frames = await walk(t => [2 * (1 - t / 4), 6 * (1 - t / 4)], 2, tilt), first = frames.findIndex(anyDanger);
    assert(first >= 0 && 4 - first / 10 >= 2.5, `偏移 ${tilt} 像素：要在約 3 秒前判定，實際第 ${first} 幀`);
    assert(Math.abs(frames[first][0].ttcSec - (4 - first / 10)) < 0.4, `偏移 ${tilt} 像素：TTC ${frames[first][0].ttcSec}`);
    const passing = await walk(t => [1.1, 9 - 2.5 * t], 2.4, tilt), bad = passing.findIndex(anyDanger);
    assert(bad < 0, `偏移 ${tilt} 像素：錯身而過第 ${bad} 幀誤判會撞上`);
  }
});
test("腳底向量：對方停下來或走開，倒數就停", async () => {
  // 斜向走來、腳出了畫面之後（約 3 公尺）掉頭走開
  const frames = await walk(t => (t < 2 ? [2 * (1 - t / 4), 6 * (1 - t / 4)] : [1 + 0.3 * (t - 2), 3 + 1.2 * (t - 2)]), 4);
  assert(frames.slice(0, 20).some(anyDanger), "走過來的時候要報");
  assert(!frames.slice(-8).some(anyDanger), "走開之後不能還在倒數");
});
test("腳底向量：腳出畫面後對方停在面前不動，倒數 1 秒內要放掉", async () => {
  // 12-04 實機截圖：同學走到約 1.6 m 停下站著，畫面仍是「即將撞上、TTC 0.0」。
  // 腳底向量的倒數（groundHold）原本不看「頭頂沒在長大」，人停下也照樣倒數最多 3 秒
  const stopT = 2.6, stopAt = [2 * (1 - stopT / 4), 6 * (1 - stopT / 4)];   // 停在約 2.1 m，腳已出畫面
  const frames = await walk(t => (t < stopT ? [2 * (1 - t / 4), 6 * (1 - t / 4)] : stopAt), 4.5);
  assert(frames.slice(0, 26).some(anyDanger), "走過來的時候要報");
  const late = frames.slice((stopT + 1) * 10).findIndex(anyDanger);
  assert(late < 0, `停下超過 1 秒還在報（停下後第 ${(1 + late / 10).toFixed(1)} 秒）`);
  const saved = C.GROUND_HOLD_STOP_RATE;
  try {
    C.GROUND_HOLD_STOP_RATE = 0;
    const old = await walk(t => (t < stopT ? [2 * (1 - t / 4), 6 * (1 - t / 4)] : stopAt), 4.5);
    assert(old.slice((stopT + 1) * 10).some(anyDanger), "（對照）關掉時應重現「停下還在倒數」");
  } finally { C.GROUND_HOLD_STOP_RATE = saved; }
});
test("從側邊走出畫面的人不用預測位置暫留（EXIT_SIDE_NO_HOLD）", async () => {
  // 12-04 實機錄影：人從左邊走出去後，暫留的框和警報保留讓「即將撞上」多亮約 1.5 秒
  const boxAt = n => {
    const b = personBox(0.3 - 2.0 * n / 10, 2.6);   // 在 2.6 m 處以每秒 2 m 往左走出畫面
    return b[2] <= 2 ? [] : [[Math.max(0, b[0]), b[1], b[2], b[3]]];
  };
  let gone = 0; while (boxAt(gone).length) gone++;
  const run = async () => {
    const det = new HazardDetector(new FakeCrowd(boxAt), null), frames = [];
    for (let i = 0; i < gone + 6; i++) frames.push(await det.process(scene, (i + 1) / 10));
    return frames;
  };
  const saved = C.EXIT_SIDE_NO_HOLD;
  try {
    C.EXIT_SIDE_NO_HOLD = false;
    assert((await run()).slice(gone).some(f => f.length), "（對照）關掉時會用預測位置暫留");
    C.EXIT_SIDE_NO_HOLD = true;
    const frames = await run();
    assert(frames[1].length, "走出去之前要追蹤得到");
    assert(!frames.slice(gone).some(f => f.length), `走出畫面後還有暫留的框：${frames.slice(gone).map(f => f.length)}`);
  } finally { C.EXIT_SIDE_NO_HOLD = saved; }
});
test("貼著畫面邊靠近的人：被誤判成走出畫面又漏抓一幀，框不暫留但歷史接回來（EXIT_HOLD_KEEPS_HISTORY）", async () => {
  // 模擬斜向切入 7 fps 種子 21：鏡頭左右擺讓沒被切的右緣往外晃，下一幀漏抓，原本歷史整個重來，到撞上都算不出 TTC
  const G = 20;
  const boxAt = n => {
    if (n === G) return [];
    const z = 8 - 0.15 * n, h = C.CAMERA_FOCAL_LENGTH_PX * 1.7 / z, foot = 240 + C.CAMERA_FOCAL_LENGTH_PX * 1.2 / z;
    const sway = n >= G - 4 && n < G ? 10 * (n - (G - 5)) : 0;   // 漏抓前右緣往外晃
    return [[0, Math.round(foot - h), Math.round(0.3 * h + 30 - sway), Math.round(foot)]];
  };
  const run = async () => {
    const det = new HazardDetector(new FakeCrowd(boxAt), null), frames = [];
    for (let i = 0; i <= G + 1; i++) frames.push(await det.process(scene, (i + 1) / 10));
    return frames;
  };
  const saved = C.EXIT_HOLD_KEEPS_HISTORY;
  try {
    C.EXIT_HOLD_KEEPS_HISTORY = false;
    const off = await run();
    assert(Number.isFinite(off[G - 1][0]?.ttcSec), `漏抓前就要算得出 TTC：${off[G - 1][0]?.ttcSec}`);
    assert(!off[G].length, "（前提）被判成走出畫面，不暫留框");
    assert(!Number.isFinite(off[G + 1][0]?.ttcSec), "（對照）關掉時歷史重來，又出現的那幀算不出 TTC");
    C.EXIT_HOLD_KEEPS_HISTORY = true;
    const on = await run();
    assert(!on[G].length, "還是不暫留框（12-04 走出畫面後的鬼框不能回來）");
    assert(Number.isFinite(on[G + 1][0]?.ttcSec), `又出現時接回歷史：TTC ${on[G + 1][0]?.ttcSec}`);
  } finally { C.EXIT_HOLD_KEEPS_HISTORY = saved; }
});
test("前方已經沒有東西時，畫面上的警報字條很快收掉；還看得到人時照舊保留", () => {
  const hit = [track({ ttcSec: 1.5, inCollisionZone: true, onCourse: true })];
  const warmed = () => { const e = new AlertEngine(0); for (let i = 0; i <= 10; i++) e.update(hit, i / 10, false); return e; };
  const e = warmed();
  assert(e.update([], 1.2, false).bannerOn.ttc, "剛消失 0.2 秒內還在（容許漏抓一兩幀）");
  const gone = e.update([], 1.45, false);
  assert(!gone.bannerOn.ttc, "前方沒有東西 0.45 秒後字條要收掉");
  assert(gone.alarmOn.ttc, "語音的解除判斷不變（alarmOn 仍保留 ALARM_RELEASE_HOLD_SEC）");
  assert(warmed().update([track({ onCourse: true })], 1.45, false).bannerOn.ttc, "還看得到人（判定閃斷）時照舊保留");
});
test("腳底向量：斜向切進來、會在面前撞上的人要報", async () => {
  // 使用者往前走 1.2 m/s，對方從左邊橫著走過來，兩人 3.5 秒後走到同一點
  const frames = await walk(t => [-1.75 + 0.5 * t, 5.5 - 1.2 * t - 0.37 * t], 3);
  assert(frames.some(anyDanger), "要判定會撞上");
});

// ---------- 交錯（對向錯身而過）：不能太早喊、不能一直重複、聲音不能亂跳 ----------
// 把偵測結果接到警報規則，回傳念過的句子與每一幀的警示音（每秒 10 幀）
async function walkAndListen(path, seconds) {
  const frames = await walk(path, seconds), engine = new AlertEngine(0), said = [], beeps = [];
  frames.forEach((tracks, i) => {
    const u = engine.update(tracks, (i + 1) / 10, false);
    said.push(...texts(u)); beeps.push(u.beep);
  });
  return { said, beeps };
}
test("交錯：對向走來、橫向隔 0.7 公尺錯身而過，不喊危險也不說很快", async () => {
  // 兩個人對向走（相對 2.5 m/s），從 10 公尺外走到身邊。畫面外推在 8 公尺外會把他算成「會撞上」
  for (const side of [0.7, -0.7, 0.9]) {
    const { said, beeps } = await walkAndListen(t => [side, 10 - 2.5 * t], 3.8);
    eq(said, [], `橫向隔 ${side} 公尺`);
    assert(beeps.every(b => !b), `橫向隔 ${side} 公尺不該有警示音`);
  }
});
test("交錯：正面走來的人照樣在 3 秒前喊危險、再喊停", async () => {
  for (const side of [0, 0.2]) {
    const { said } = await walkAndListen(t => [side, 10 - 2.5 * t], 3.8);
    eq(said.slice(0, 3), ["注意，正前方行人", "危險", "停"], `橫向隔 ${side} 公尺`);
  }
  const frames = await walk(t => [0, 10 - 2.5 * t], 3.8), first = frames.findIndex(anyDanger);
  assert(first >= 0 && 4 - (first + 1) / 10 >= 2.6, `第 ${first} 幀才判定，離撞上只剩 ${(4 - (first + 1) / 10).toFixed(1)} 秒`);
});
test("交錯：只有一幀判定會撞上（框抖了一下）不算", async () => {
  // 站在 4 公尺外不動的人，框高只在某一幀跳了一下
  const det = new HazardDetector(new FakeCrowd(n => [personBox(0.2, n === 12 ? 3.6 : 4)]), null);
  for (let i = 0; i < 25; i++) assert(!anyDanger(await det.process(scene, (i + 1) / 10)), `第 ${i} 幀誤判會撞上`);
});
test("交錯：一串人陸續走來，同一句話不會連續念，「停」不受限", () => {
  const engine = new AlertEngine(0), spoken = [];
  // 每 2.5 秒換一個新的人（新的追蹤編號），都在右前方、都判定會撞上
  for (let i = 0; i < 100; i++) {
    const t = i / 10, id = 1 + Math.floor(t / 2.5);
    texts(engine.update([track({ trackId: id, ttcSec: 2.6, inCollisionZone: true, horizontalPosition: "right" })], t, false))
      .forEach(x => spoken.push([t, x]));
  }
  assert(spoken.length >= 2, "隔得夠久還是要再提醒");
  for (let i = 1; i < spoken.length; i++) {
    assert(spoken[i][0] - spoken[i - 1][0] >= C.SAME_TEXT_GAP_SEC - 1e-9, `同一句只隔 ${spoken[i][0] - spoken[i - 1][0]} 秒：${JSON.stringify(spoken)}`);
  }
  const u = engine.update([track({ trackId: 99, ttcSec: 1, inCollisionZone: true, horizontalPosition: "right" })], 10.1, false);
  eq(texts(u), ["停，右前方行人"]);
  eq(texts(new AlertEngine(0).update([track({ trackId: 1, ttcSec: 1, inCollisionZone: true })], 0, false)), ["停，正前方行人"]);
});
test("交錯：判定在邊緣閃爍時，警示音節奏不會快慢快慢亂跳", () => {
  const engine = new AlertEngine(0), patterns = [];
  // 一台橫越的機車（慢節奏），會撞上的判定每隔一幀有、一幀沒有（快節奏）
  for (let i = 0; i < 30; i++) {
    const hit = i % 2 === 0;
    const u = engine.update([track({ speedLevel: "fast", speedSource: "lateral", speedPctS: 90, ttcSec: 2, inCollisionZone: hit, distanceM: 6 })], i / 10, false);
    patterns.push(JSON.stringify(u.beep));
  }
  eq(new Set(patterns).size, 1, "節奏應該維持在比較急的那一種");
  // 變急要馬上變；危險過了、穩定一小段時間後才變緩
  const calm = [];
  for (let i = 30; i < 50; i++) calm.push(engine.update([track({ speedLevel: "fast", speedSource: "lateral", speedPctS: 90, ttcSec: 2, distanceM: 6 })], i / 10, false).beep);
  eq(calm[0], A.beepPattern("near")); eq(calm.at(-1), A.beepPattern("far"));
  eq(engine.update([track({ ttcSec: 1, inCollisionZone: true })], 5.0, false).beep, A.beepPattern("close"));
});

test("危險消失：警示音馬上停、念到一半的警報切掉，漏抓一幀不算消失", () => {
  const engine = new AlertEngine(0), near = [nearPerson()];
  assert(engine.update(near, 0, false).beep);
  assert(engine.update([], 0.1, true).beep, "只漏抓一幀，警示音不能斷");
  assert(!engine.update([], 0.1, true).hush);
  assert(engine.update(near, 0.2, true).beep);
  const gone = engine.update([], 0.2 + C.BEEP_OFF_HOLD_SEC, true);
  eq(gone.beep, null); assert(gone.hush, "還在念的警報要切掉");
  assert(!engine.update([], 30, true).hush, "很久以後的語音不是警報（例如電量提醒），不能切");
  // 路徑上還看得到人（判定只是閃斷）：多等一下才切；「停」不切
  const e2 = new AlertEngine(0), hit = track({ ttcSec: 2.5, inCollisionZone: true });
  e2.update([hit], 0, false);
  assert(!e2.update([track()], C.BEEP_OFF_HOLD_SEC + 0.1, true).hush, "對方還在路徑上，不能把危險念到一半切掉");
  assert(e2.update([track()], C.ALARM_RELEASE_HOLD_SEC + 0.1, true).hush);
  const e3 = new AlertEngine(0);
  e3.update([track({ ttcSec: 1, inCollisionZone: true })], 0, false);
  assert(!e3.update([], 1, true).hush, "「停」要念完");
});

test("剛看到的遠處小框：框高抖幾個像素不算靠近，也不會喊停", async () => {
  // 20 公尺外的機車（框高約 42 像素）其實沒在靠近，框高每幀上下抖 3 像素
  const jitter = [0, 3, -2, 3, 1, 4, -1, 3, 0, 4, 2, 5];
  const det = new HazardDetector(new FakeCrowd(n => [[300, 300 - 42 - jitter[n % jitter.length], 340, 300]]), null);
  det.yolo.detect = async function () { return this.boxes(this.calls++).map(box => ({ box, score: 0.9, rawLabel: "motorcycle" })); };
  for (let i = 0; i < 30; i++) assert(!anyDanger(await det.process(scene, (i + 1) / 10)), `第 ${i} 幀誤判會撞上`);
});

// ---------- 人多：框常常有一兩幀框錯，不能因此亂報 ----------
test("人多：某一幀把兩個人框成一個大框，不算靠近、不算很快、距離分級不變", async () => {
  // 站在 4 公尺外不動的人；第 12、20 幀跟旁邊的人被框在一起（寬變兩倍、高多兩成）
  const normal = [290, 180, 350, 350], merged = [290, 150, 410, 350];
  const det = new HazardDetector(new FakeCrowd(n => [n === 12 || n === 20 ? merged : normal]), null), engine = new AlertEngine(0);
  for (let i = 0; i < 30; i++) {
    const tracks = await det.process(scene, (i + 1) / 10);
    assert(!anyDanger(tracks), `第 ${i} 幀誤判會撞上`);
    assert(tracks.every(tr => tr.speedLevel === "slow" && tr.proximityLevel === "GREEN"), `第 ${i} 幀：${tracks.map(tr => tr.speedLevel + tr.proximityLevel)}`);
    const u = engine.update(tracks, (i + 1) / 10, false);
    eq(u.speech, []); eq(u.beep, null);
  }
});
test("人多：一出現就很大的框（框錯）先不報很近，持續存在才報", () => {
  const engine = new AlertEngine(0), big = age => [nearPerson(0.9, 7, { ageSec: age })];
  eq(engine.update(big(0), 0, false).speech, []); eq(engine.update(big(0.1), 0.1, false).beep, null);
  eq(texts(engine.update(big(C.ALARM_MIN_TRACK_AGE_SEC), 0.5, false)), ["正前方，行人很近"]);
});
test("框高成長率：一兩個跳掉的樣本不影響（Theil–Sen）", () => {
  const ts = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], clean = ts.map(t => 1190 / (9 - 2.5 * t));
  const spiked = clean.map((v, i) => (i === 4 ? v * 1.25 : v));
  close(A.loomingRate(ts, clean), 2.5 / (9 - 2.5 * 0.7), 1e-6);
  close(A.loomingRate(ts, spiked), A.loomingRate(ts, clean), 0.02);
});

// ---------- 模型下載：斷線、卡住、不完整都要拿到完整的檔案 ----------
const DATA = Uint8Array.from({ length: 1000 }, (_, i) => i % 251);
function fakeServer(script) {
  // script[i]：第 i 次要求的行為 {cut: 傳到第幾位元組就斷, stall: true, status, noRange: true}
  const real = globalThis.fetch, seen = [];
  globalThis.fetch = async (url, options = {}) => {
    const range = options.headers?.Range;
    const from = range ? Number(/bytes=(\d+)-/.exec(range)[1]) : 0;
    const step = script[seen.length] || {};
    seen.push(range || "");
    if (step.reject) throw new TypeError("network error");
    if (step.status) return new Response("", { status: step.status });
    const start = step.noRange ? 0 : from, end = step.cut ?? DATA.length, body = DATA.slice(start, Math.max(start, end));
    let sent = false;
    const stream = new ReadableStream({ pull(c) {
      if (!sent && body.length) { sent = true; c.enqueue(body); return; }   // 先把資料交出去，下一次才斷（立刻出錯的話資料會被丟掉）
      if (step.stall) {
        options.signal?.addEventListener("abort", () => c.error(new DOMException("aborted", "AbortError")));
        return new Promise(() => {});
      }
      if (step.cut != null) c.error(new TypeError("network error")); else c.close();
    } });
    const size = DATA.length - start;
    return new Response(stream, { status: range && !step.noRange ? 206 : 200, headers: { "content-length": String(size) } });
  };
  return { seen, restore: () => { globalThis.fetch = real; } };
}
const fastRetry = { stallMs: 80, retryMs: 1 };
async function downloadsCompletely(script, check = () => {}) {
  const srv = fakeServer(script);
  try {
    const bytes = await downloadWithRetry("x.onnx", () => {}, fastRetry);
    eq(bytes.length, DATA.length);
    assert(bytes.every((v, i) => v === DATA[i]), "內容要完全一樣");
    check(srv.seen);
  } finally { srv.restore(); }
}
test("下載：傳到一半斷線，接著傳不用重來", () => downloadsCompletely([{ cut: 400 }, {}], s => eq(s, ["", "bytes=400-"])));
test("下載：反覆斷線只要有進度就繼續", () => downloadsCompletely(
  [100, 200, 300, 400, 500, 600, 700, 800].map(cut => ({ cut })).concat([{}])));
test("下載：網路卡住不報錯時也會自己接著傳", () => downloadsCompletely([{ cut: 300, stall: true }, {}], s => eq(s[1], "bytes=300-")));
test("下載：伺服器不支援接續就從頭傳，內容不會重複", () => downloadsCompletely([{ cut: 500 }, { noRange: true }]));
test("下載：一時連不上會重試", () => downloadsCompletely([{ reject: true }, { status: 503 }, { reject: true }, {}]));
test("下載：一直連不上才放棄，檔案不存在馬上放棄", async () => {
  for (const [script, calls] of [[Array(9).fill({ reject: true }), 5], [[{ status: 404 }], 1]]) {
    const srv = fakeServer(script);
    let failed = false;
    try { await downloadWithRetry("x.onnx", () => {}, fastRetry); } catch (e) { failed = true; }
    srv.restore();
    assert(failed);
    eq(srv.seen.length, calls);
  }
});

// ---------- 科展版：地面高低差、紅綠燈、斑馬線、實測紀錄 ----------
// 合成深度圖：鏡頭高 1.2 公尺，逆深度 = (列 − 地平線) ÷ 地面在鏡頭下幾公尺，再乘比例加位移
// curve：模擬 Depth Anything 在平地上也會彎（真實照片實測：近處飽和，越下面增加得越慢）
function stepDisparity(groundBelow, { w = 266, h = 196, seed = 1, curve = 0 } = {}) {
  const data = new Float32Array(w * h);
  let r = seed;
  const noise = () => { r = (r * 16807) % 2147483647; return (r / 2147483647 - 0.5) * 0.01; };
  for (let y = 0; y < h; y++) {
    const below = Math.max(y - h / 2, 0.5);
    const v = groundBelow(y, below);
    for (let x = 0; x < w; x++) data[y * w + x] = 3 * (curve ? v - curve * v * v : v) + 0.7 + noise();
  }
  return { data, width: w, height: h };
}
const EDGE = 150;
const stairsDown = (y, b) => b / (y < EDGE ? 2.2 : 1.2);        // 邊緣後面的地面低 1 公尺（往下的樓梯）
test("平地沒有高低差（含仿射位移與雜訊）", () => eq(findGroundSteps(stepDisparity((y, b) => b / 1.2), 133), null));
test("平地：深度模型輸出是彎的也不誤報（真實照片的情況）", () => {
  eq(findGroundSteps(stepDisparity((y, b) => b / 1.2, { curve: 0.006 }), 133), null);
});
test("往下的落差：邊緣處突然變遠", () => {
  const st = findGroundSteps(stepDisparity(stairsDown), 133);
  eq(st && st.kind, "level");
  assert(Math.abs(st.row - EDGE) <= 4, `邊緣列 ${st.row}`);
});
test("往上的台階：一段立面（逆深度不變）", () => {
  const face = (EDGE - 100) / 1.2;     // 邊緣處的逆深度，立面上不變
  const st = findGroundSteps(stepDisparity((y, b) => (y >= EDGE ? b / 1.2 : y >= EDGE - 14 ? face : b / 1.03)), 133);
  eq(st && st.kind, "level");
});
test("行人擋住的部分不算落差", () => {
  const d = stepDisparity(stairsDown);
  const exclude = new Uint8Array(d.width * d.height).fill(1);
  eq(findGroundSteps(d, 133, exclude), null);
});
test("偵測器：高低差變成靜態障礙，連續兩次才警示", () => {
  const det = new HazardDetector(null, null);
  const found = det.depthHazards(stepDisparity(stairsDown), [], 320, 640, 480);
  eq(found.map(f => f.kind), ["level"]);
  assert(found[0].distanceM > 0 && found[0].distanceM <= C.STEP_ALERT_DISTANCE_M, `距離 ${found[0].distanceM}`);
  det.confirmStatic(found, 0); eq(det.staticState.get("level").confirmed, false);
  det.confirmStatic(found, 0.7); eq(det.staticState.get("level").confirmed, true);
});
test("柱子只在路徑一部分：不算高低差（台階要橫跨整條路）", () => {
  const d = stepDisparity((y, b) => b / 1.2);
  // 路徑左半（x 100～130）有一根近處的柱子：逆深度從上到下都一樣
  for (let y = 60; y < d.height; y++) for (let x = 100; x < 130; x++) d.data[y * d.width + x] = 3 * 60 / 1.2 + 0.7;
  const sides = {};
  eq(findGroundSteps(d, 133, null, C.COLLISION_ZONE_RATIO, sides), null);
  assert(!sides.groundSeen && !sides.bands[sides.bands.length - 1]?.row, "柱子那一條不是地面，其他條是平地");
});
test("仰拍：中間沒有往前延伸的地面就不判斷", () => {
  const d = stepDisparity(y => 0.05 + 0.001 * y);                  // 幾乎都是遠處（天空、燈桿），越下面只近一點點
  eq(findGroundSteps(d, 133), null);
});
test("偵測器：手機明顯傾斜時不判斷地面高低差，也不報斑馬線", () => {
  const det = new HazardDetector(null, null);
  det.tiltOk = false;
  eq(det.depthHazards(stepDisparity(stairsDown), [], 320, 640, 480), []);
  eq(det.groundFlat, false);
  det.tiltOk = true;
  det.depthHazards(stepDisparity((y, b) => b / 1.2), [], 320, 640, 480);
  eq(det.groundFlat, true);
});
test("紅綠燈：好幾個燈同一個顏色才說，一紅一綠就不說", () => {
  eq(pickLight([{ color: "red" }, { color: null }, { color: "red" }]), "red");
  eq(pickLight([{ color: "green" }, { color: "red" }]), null);
  eq(pickLight([{ color: null }]), null);
  eq(pickLight([]), null);
});
test("紅綠燈：看得到行人號誌就只聽它的，車用燈不管", () => {
  eq(pickLight([{ color: "green" }, { color: "red", ped: true }]), "ped_red");   // 車用綠燈＋行人紅燈：說行人紅燈
  eq(pickLight([{ color: "red" }, { color: "green", ped: true }]), "ped_green");
  eq(pickLight([{ color: "green", ped: true }, { color: "red", ped: true }]), null);   // 兩個行人號誌不同色：不說
  eq(pickLight([{ color: "red" }, { color: null, ped: true }]), "red");          // 行人號誌分不出顏色：照舊看其他燈
  eq(C.SIGNAL_TEXT.ped_green, "前方行人綠燈");
});
test("紅綠燈顏色：綠色燈殼和樹葉不算綠燈，亮的青綠色 LED 才算", () => {
  const w = 40, h = 40, fill = rgb => { const d = new Uint8ClampedArray(w * h * 4); for (let i = 0; i < d.length; i += 4) d.set([...rgb, 255], i); return d; };
  eq(trafficLightColor(fill([50, 115, 85]), w, [0, 0, w, h]), null);     // 台灣燈殼的綠漆：暗（亮度約 0.45）
  eq(trafficLightColor(fill([150, 210, 40]), w, [0, 0, w, h]), null);    // 樹葉：黃綠色（色相約 80°）
  eq(trafficLightColor(fill([40, 230, 190]), w, [0, 0, w, h]), "green"); // 亮的青綠色 LED
});
test("影片分析：CSV、設定覆寫檢查、幀時間", () => {
  eq(toCsv([{ a: 1, b: "x,y" }, { a: 2, c: '說"停"' }]), ['a,b,c', '1,"x,y",', '2,,"說""停"""'].join("\n"));
  eq(toCsv([]), "");
  eq(parseOverrides("", C), {});
  eq(parseOverrides('{"ABLATE_TRACKER":true}', C), { ABLATE_TRACKER: true });
  let err = ""; try { parseOverrides('{"ABLATE_TRAKER":true}', C); } catch (e) { err = e.message; }
  assert(err.includes("沒有這個設定"), "打錯名稱要報錯");
  err = ""; try { parseOverrides('{"INFERENCE_SIZE":"448"}', C); } catch (e) { err = e.message; }
  assert(err.includes("number"), "型別不對要報錯");
  eq(frameTimes(1, 4), [0, 0.25, 0.5, 0.75]);
  eq(frameTimes(0, 30), []);
  eq(frameTimes(Infinity, 30), []);   // 沒寫長度的 webm
  // 實驗一：真實碰撞在 5 秒，估計值每幀多 0.2 秒；只算真實 TTC ≤ 3 秒的幀、只看出現最多幀的物體
  const rows = [1, 2, 2.5, 3, 4].map(t => ({ id: 7, t, predicted: 0, ttc: +(5 - t + 0.2).toFixed(1) }))
    .concat([{ id: 9, t: 3, predicted: 0, ttc: 0.1 }, { id: 7, t: 4.5, predicted: 1, ttc: 9 }]);
  eq(ttcError(rows, 5), { id: 7, n: 4, mae: 0.2 });
  eq(ttcError([], 5), null);
  // 多人影片：路過的人（9 號）出現比較多幀，但會撞上的人（7 號）走得比較近、框比較大，要量 7 號（IMG_4648）
  const crowd = [1, 2, 2.5, 3, 4].map(t => ({ id: 7, t, predicted: 0, ttc: +(5 - t + 0.2).toFixed(1), y1: 100, y2: 100 + 60 * t }))
    .concat([0.5, 1, 1.5, 2, 2.5, 3, 3.5].map(t => ({ id: 9, t, predicted: 0, ttc: 0.1, y1: 200, y2: 320 })));
  eq(ttcError(crowd, 5).id, 7);
});
test("實驗二：標註檔、每段第一句警報、精確率／召回率／F1／提前時間／方向", () => {
  const labels = parseLabels("\uFEFF檔名,應警示,碰撞時刻,方向\na.mp4,1,4.0,中\nb.mp4,1,3.0,左\nc.mp4,0,,\nd.mp4,1,5.0,右\ne.mp4,0,,");
  eq(labels.get("a"), { alert: true, tc: 4, dir: "center" });
  let err = ""; try { parseLabels("檔名,應警示\nx,2"); } catch (e) { err = e.message; }
  assert(err.includes("1 或 0"), "應警示只能 1 或 0");
  const speech = (t, text) => ({ kind: "speech", t, text });
  eq(clipAlert([speech(1, "前方紅燈"), speech(2.5, "注意，正前方行人"), speech(3, "危險")]),
     { alerted: true, firstT: 2.5, dir: "center", count: 2, tierT: { 注意: 2.5, 危險: 3 } });
  eq(clipAlert([speech(1, "行人很近")]).alerted, false);   // 靠近提醒不是碰撞警報
  // 第一句「注意」講的是旁邊路過的人，「停」才是快撞上的那個：方向看「停」（IMG_4648）
  eq(clipAlert([speech(2.3, "注意，左前方行人"), speech(3.1, "停，正前方行人")]).dir, "center");
  const clips = [
    { file: "a.mp4", alerted: true, firstT: 1.5, dir: "center", tierT: { 注意: 1.5, 危險: 3, 停: 4.5 } },   // 正確警示，提前 2.5 秒，方向對；「停」在碰撞後不算
    { file: "b.mp4", alerted: true, firstT: 3.5, dir: "left" },     // 碰撞後才響：漏報（太晚）
    { file: "c.mp4", alerted: true, firstT: 2, dir: "right" },      // 誤報
    { file: "d.mp4", alerted: true, firstT: 3.5, dir: "center" },   // 正確警示，提前 1.5 秒，方向錯
    { file: "e.mp4", alerted: false, firstT: null, dir: null },     // 正確安靜
    { file: "z.mp4", alerted: false, firstT: null, dir: null },     // 沒標註
  ];
  const r = evaluateClips(clips, labels);
  eq([r.tp, r.fp, r.fn, r.tn], [2, 1, 1, 1]);
  eq([r.precision, r.recall, r.f1, r.dirAccuracy, r.leadMean], [0.667, 0.667, 0.667, 0.5, 2]);
  eq(r.unlabeled, ["z.mp4"]);
  eq(r.leadByTier, { 注意: { n: 1, mean: 2.5 }, 危險: { n: 1, mean: 1 }, 停: { n: 0, mean: null } });
  eq(r.rows.find(x => x.檔名 === "b.mp4").結果, "漏報（太晚）");
  eq(labelTemplate(["clip10.mp4", "clip2.mp4"]), ["檔名,應警示,碰撞時刻,方向", "clip2.mp4,,,", "clip10.mp4,,,"].join("\n"));   // 數字照大小排
  eq(parseLabels(labelTemplate(["x.mp4"]).replace("x.mp4,,,", "x.mp4,1,,")).get("x").alert, true);   // 範本填完就能直接讀
});
test("boxNoise：量得回已知的框抖動與漏抓，整個畫面一起晃不算框的雜訊", () => {
  // 30 幀影片、走近的人：側邊 σ 2 px、下緣 σ 4 px，畫面另外上下左右晃 ±20 px；中間 6 幀漏抓
  let s = 7;
  const rand = () => (s = (s * 16807) % 2147483647) / 2147483647;
  const gauss = () => Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand());
  const rows = [];
  for (let i = 0; i < 600; i++) {
    const t = i / 30, h = 100 + 4 * t, shake = 20 * Math.sin(2 * Math.PI * 1.8 * t);
    const box = [180 - h / 4 + 2 * gauss(), 300 - h + 2 * gauss(), 180 + h / 4 + 2 * gauss(), 300 + 4 * gauss()].map(v => v + shake);
    const [x1, y1, x2, y2] = box.map(Math.round);
    rows.push({ file: "a.mp4", frame: i, t, id: 1, label: "person", predicted: i >= 300 && i < 306 ? 1 : 0, x1, y1, x2, y2 });
  }
  rows.push({ file: "a.mp4", frame: 0, t: 0, id: 9, label: "car", predicted: 0, x1: 0, y1: 0, x2: 359, y2: 639 });   // 只看行人；這一列也撐出畫面大小
  const { dropout, bins } = boxNoise(rows);
  close(dropout, 6 / 600, 1e-9);
  const b = bins.find(x => x.n);
  assert(Math.abs(b.side - 2) < 0.5 && Math.abs(b.bottom - 4) < 1, `側邊 ${b.side.toFixed(2)}、下緣 ${b.bottom.toFixed(2)}`);
  // 分析頁改成每秒 10 幀時（每幀都是一個樣本），也要量得到，不能因為時間間隔不同就全部丟掉
  const at10 = boxNoise(rows.filter(r => r.frame % 3 === 0).map(r => ({ ...r, frame: r.frame / 3 })), 10).bins.find(x => x.n);
  assert(at10 && Math.abs(at10.side - 2) < 0.5, `每秒 10 幀：側邊 ${at10?.side.toFixed(2)}`);
});
test("消融：ABLATE_TRACKER 時改用簡單配對，同一個物體仍是同一個編號", () => {
  const keep = C.ABLATE_TRACKER;
  C.ABLATE_TRACKER = true;
  try {
    const tr = new ByteTracker();
    const det = (x, s = 0.9) => ({ box: [x, 100, x + 50, 220], score: s, rawLabel: "person" });
    const a = tr.update([det(100)], 0.1), b = tr.update([det(104)], 0.2);
    eq(a.length, 1); eq(b.length, 1); eq(a[0].id, b[0].id);
    eq(tr.update([det(300, 0.2)], 0.3).length, 0);   // 低信心框不延續軌跡
  } finally { C.ABLATE_TRACKER = keep; }
});
test("椅子等障礙物不說速度快，也不算最快的物體", () => {
  const chair = { rawLabel: "chair", label: "障礙物", speedLevel: "fast", speedPctS: 90, collisionProbability: 10, ttcSec: Infinity };
  eq(speedDescription(chair), "你正在靠近");
  eq(speedDescription({ ...chair, speedLevel: "slow" }) === "你正在靠近", false);
  eq(frameSummary([chair]).fastest, null);
  const bike = { ...chair, rawLabel: "bicycle", label: "腳踏車", speedPctS: 40 };
  eq(frameSummary([chair, bike]).fastest.label, "腳踏車");
});
test("行人號誌：小綠人上面有倒數數字才算，只有一團綠點不算", () => {
  const w = 320, h = 240;
  const frame = () => { const d = new Uint8ClampedArray(w * h * 4); for (let i = 0; i < d.length; i += 4) { d[i] = d[i + 1] = d[i + 2] = 40; d[i + 3] = 255; } return d; };
  // LED 點：每 6 像素一顆 3×3 的亮點
  const dots = (d, x1, y1, x2, y2, rgb) => { for (let y = y1; y < y2; y += 6) for (let x = x1; x < x2; x += 6)
    for (let dy = 0; dy < 3; dy++) for (let dx = 0; dx < 3; dx++) d.set(rgb, ((y + dy) * w + x + dx) * 4); };
  const green = [40, 230, 190], orange = [250, 150, 30];
  const both = frame(); dots(both, 140, 40, 180, 80, orange); dots(both, 140, 90, 180, 150, green);
  eq(pedestrianSignals(both, w, h).map(s => s.color), ["green"]);
  const alone = frame(); dots(alone, 140, 90, 180, 150, green);
  eq(pedestrianSignals(alone, w, h), []);
  // 整條流程：隔幀掃描（PED_EVERY_N_FRAMES）時，小綠人一直在畫面裡仍會念「前方行人綠燈」，而且只念一次
  const cues = new SceneCues(), said = [];
  for (let i = 0; i < 10; i++) said.push(...cues.update({ signals: [], rgba: both, crosswalk: false, w, h, pathCenterX: w / 2, now: i * 0.1 }));
  eq(said.map(s => s.text), [C.SIGNAL_TEXT.ped_green]);
});
test("高低差的語音", () => {
  const e = new AlertEngine();
  const u = e.update([], 0, false, { staticHazards: [{ kind: "level", label: C.STATIC_TEXT.level, box: [200, 300, 440, 340], distanceM: 4, horizontalPosition: "center" }] });
  eq(texts(u), ["正前方，地面有高低差"]);
});

function lightImage(rgb, w = 30, h = 70) {
  const px = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) px.set([35, 35, 38, 255], i * 4);
  const cy = rgb === null ? -99 : 15;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if ((x - 15) ** 2 + (y - cy) ** 2 < 64) px.set([...rgb, 255], (y * w + x) * 4);
  }
  return px;
}
test("紅綠燈顏色", () => {
  eq(trafficLightColor(lightImage([255, 40, 30]), 30, [0, 0, 30, 70]), "red");
  eq(trafficLightColor(lightImage([20, 230, 170]), 30, [0, 0, 30, 70]), "green");   // 台灣的綠燈偏藍綠
  eq(trafficLightColor(lightImage([255, 200, 20]), 30, [0, 0, 30, 70]), "yellow");
  eq(trafficLightColor(lightImage(null), 30, [0, 0, 30, 70]), null);                 // 沒亮
});

// 路面：下半部畫橫條（white 時是白漆，否則是 color 色的漆）
// road(y)：路面亮度（預設固定的深灰柏油）
function roadRGBA(stripeRows, { w = 320, h = 240, color = [210, 210, 210], road = () => 70 } = {}) {
  const a = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const g = road(y), c = y >= h * 0.45 && stripeRows(y) ? color : [g, g, g + 2];
    a.set([...c, 255], (y * w + x) * 4);
  }
  return a;
}
// 透視中的斑馬線：從畫面 0.45 高度往下，白條與間隔越來越粗（遠處細、近處粗）
const perspectiveBands = (top, heights) => { const out = []; let y = top; for (const hh of heights) { out.push([y, y + hh]); y += hh * 2; } return out; };
const ZEBRA = perspectiveBands(110, [6, 8, 11, 15, 20]);
const zebra = y => ZEBRA.some(([a, b]) => y >= a && y < b);
const stairsLike = y => y >= 110 && Math.floor((y - 110) / 12) % 2 === 0;   // 每一條一樣粗
test("斑馬線：好幾條寬扁、越近越粗的白色橫條", () => {
  assert(crosswalkStripes(roadRGBA(zebra), 320, 240, 160) >= C.CROSSWALK_MIN_STRIPES);
  eq(crosswalkStripes(roadRGBA(() => false), 320, 240, 160), 0);                           // 一般柏油路
  assert(crosswalkStripes(roadRGBA(stairsLike), 320, 240, 160) < C.CROSSWALK_MIN_STRIPES, "一樣粗的白條（樓梯、路面邊線）不算");
  eq(crosswalkStripes(roadRGBA(zebra, { color: [230, 200, 40] }), 320, 240, 160), 0);      // 黃色標線不是白漆
  const vertical = new Uint8ClampedArray(320 * 240 * 4);                                    // 直條紋（欄杆影子）
  for (let i = 0; i < 320 * 240; i++) vertical.set(Math.floor((i % 320) / 10) % 2 ? [210, 210, 210, 255] : [70, 70, 72, 255], i * 4);
  eq(crosswalkStripes(vertical, 320, 240, 160), 0);
});
test("斑馬線：晴天路面越近越亮時仍認得斑馬線，只有亮的路面不算", () => {
  // 防護用：改成「比上下附近亮」之後，亮度漸變的路面不能被當成白漆。真正的改善要看真實照片（tests/field.html）
  const sunny = y => Math.round(90 + 125 * Math.max(0, y - 108) / (240 - 108));
  assert(crosswalkStripes(roadRGBA(zebra, { road: sunny, color: [235, 235, 235] }), 320, 240, 160) >= C.CROSSWALK_MIN_STRIPES);
  eq(crosswalkStripes(roadRGBA(() => false, { road: sunny }), 320, 240, 160), 0);   // 只有越來越亮的路面，沒有斑馬線
});
test("燈號：連續看到才說，改變時馬上說，不重複", () => {
  const cues = new SceneCues();
  const px = (rgb) => { const w = 320, h = 240, a = new Uint8ClampedArray(w * h * 4); for (let i = 0; i < w * h; i++) a.set([35, 35, 38, 255], i * 4);
    for (let y = 20; y < 36; y++) for (let x = 154; x < 166; x++) a.set([...rgb, 255], (y * w + x) * 4); return a; };
  const red = px([255, 40, 30]), green = px([20, 230, 170]), sig = [{ box: [150, 10, 170, 60], score: 0.8 }];
  const said = [];
  let t = 0;
  for (let i = 0; i < 10; i++, t += 0.1) said.push(...cues.update({ signals: sig, rgba: red, w: 320, h: 240, pathCenterX: 160, now: t }));
  eq(said.map(s => s.text), ["前方紅燈"]);
  said.length = 0;
  for (let i = 0; i < 10; i++, t += 0.1) said.push(...cues.update({ signals: sig, rgba: green, w: 320, h: 240, pathCenterX: 160, now: t }));
  eq(said.map(s => s.text), ["前方綠燈"]);
  // 旁邊路口的燈不算
  const side = new SceneCues(); said.length = 0;
  for (let i = 0; i < 10; i++) said.push(...side.update({ signals: [{ box: [290, 10, 310, 60], score: 0.8 }], rgba: red, w: 320, h: 240, pathCenterX: 160, now: i / 10 }));
  eq(said, []);
});
test("斑馬線語音：確認後說一次；前方有高低差（樓梯）時不判斷", () => {
  const rgba = roadRGBA(zebra);
  for (const [crosswalk, want] of [[true, [C.CROSSWALK_TEXT]], [false, []]]) {
    const cues = new SceneCues(), said = [];
    for (let i = 0; i < 20; i++) said.push(...cues.update({ rgba, crosswalk, w: 320, h: 240, pathCenterX: 160, now: i / 10 }));
    eq(said.map(s => s.text), want);
  }
});
test("紅綠燈不進碰撞追蹤", () => eq(targetClassIds().get(COCO_NAMES.indexOf("traffic light")), "traffic light"));

function memoryStorage() { const m = new Map(); return { getItem: k => m.get(k) ?? null, setItem: (k, v) => m.set(k, v) }; }
test("實測紀錄：不傳儲存空間時（app.js 的用法）用 localStorage，重新開啟網頁還讀得到", () => {
  // 以前建構時讀的是參數而不是 localStorage：重開網頁讀到 0 筆，下一次開始就把舊紀錄蓋掉
  const real = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", { value: memoryStorage(), configurable: true });
  try {
    const day1 = new FieldLog();
    day1.start(); day1.alert("前方，危險", "危險"); day1.stop();
    const day2 = new FieldLog();
    eq(day2.events.length, 3);
    day2.start();
    eq(new FieldLog().events.length, 4);
  } finally {
    if (real) Object.defineProperty(globalThis, "localStorage", real); else delete globalThis.localStorage;
  }
});
test("實測紀錄：誤報標記、漏報、摘要、CSV", () => {
  const store = memoryStorage(), log = new FieldLog(store);
  eq(log.mark("false"), "還沒開始偵測，沒有記錄");
  log.start();
  eq(log.mark("false"), "最近 15 秒沒有警報可以標記");
  log.alert("危險，正前方行人", "危險", { label: "行人", horizontalPosition: "center", ttcSec: 2.31, distanceM: 3.04, ageSec: 1.2 }, 9.6);
  log.alert("前方紅燈", "紅綠燈");
  eq(log.mark("false"), "已標記誤報");
  eq(log.mark("miss"), "已記錄漏報");
  log.stop();
  const sum = new FieldLog(store).summary();      // 存起來，重新開啟網頁還在
  eq([sum.sessions, sum.alerts, sum.falseAlarms, sum.misses, sum.falseRate], [1, 2, 1, 1, 50]);
  const csv = log.csv();
  assert(csv.startsWith("\uFEFF時間,"), "要有 BOM 與標題");
  assert(csv.includes("危險，正前方行人,行人,center,2.3,3,1.2,9.6,"), csv);
  assert(csv.includes("前方紅燈,,,,,,,誤報"), "誤報標在最近那一句");
  eq(sum.ttc["危險"], { n: 1, mean: 2.3 }, "碰撞時間統計");
  eq(sum.ttc["停"], { n: 0, mean: null });
});
test("語音：第一個人的「停」正在念、別句在排隊時，第二個人的「停」不能被丟掉；路口提示不算警報", () => {
  // 假的語音引擎：記下念了什麼、被取消幾次
  const spoken = [], fake = { speaking: false, pending: false, cancel() { fake.speaking = fake.pending = false; spoken.push("<cancel>"); },
    speak(u) { if (fake.speaking) fake.pending = true; else fake.speaking = true; spoken.push(u.text); }, getVoices: () => [] };
  const desc = Object.getOwnPropertyDescriptor(window, "speechSynthesis");
  Object.defineProperty(window, "speechSynthesis", { value: fake, configurable: true });
  try {
    const a = new AudioOutput();
    a.say("停", C.SPEECH_PRIORITY.urgent);
    a.say("危險，左前方", C.SPEECH_PRIORITY.ttc);     // 排在後面
    a.say("停", C.SPEECH_PRIORITY.urgent);            // 第二個人
    eq(spoken.filter(x => x === "停").length, 2, JSON.stringify(spoken));
    const b = new AudioOutput();
    b.say("前方紅燈", C.SPEECH_PRIORITY.scene);
    assert(!b.alarmSpeaking(), "路口提示不能讓警報規則以為警報還在念");
  } finally {
    if (desc) Object.defineProperty(window, "speechSynthesis", desc); else delete window.speechSynthesis;
  }
});
test("實測紀錄：超過 30 天的自動刪掉（威脅模型 R07）", () => {
  const store = memoryStorage(), day = 86400000;
  store.setItem("hic-fieldlog", JSON.stringify([{ t: Date.now() - 40 * day, type: "start" }, { t: Date.now() - day, type: "start" }]));
  const log = new FieldLog(store);
  eq(log.events.length, 1);
  eq(JSON.parse(store.getItem("hic-fieldlog")).length, 1, "存起來的也要刪");
});
test("實測紀錄：效能取樣（實驗四）", () => {
  const log = new FieldLog(memoryStorage());
  eq(log.perf({ fps: 12, ms: 80, yolo: "webgpu", depth: true }), null);   // 還沒開始不記
  log.start();
  log.perf({ fps: 12.04, ms: 80.4, yolo: "webgpu", depth: true });
  log.perf({ fps: 9.96, ms: 99.6, yolo: "webgpu", depth: false });
  const sum = log.summary();
  eq([sum.perfSamples, sum.fps, sum.frameMs], [2, 11, 90]);
  assert(log.csv().includes(",效能,,,,,,,,12,,80,webgpu,開"), log.csv());
});
test("鏡頭俯仰角：直立 0°、iPhone 與 Android 的 z 正負號相反、超出範圍不出錯", () => {
  eq(cameraPitchDeg(0, true), 0);
  // 平放螢幕朝上：鏡頭朝地 −90°。Android 回報 z ≈ +1，iPhone 回報 z ≈ −1
  assert(Math.abs(cameraPitchDeg(1, false) - (-90)) < 1e-9, "cameraPitchDeg(1, false)");
  assert(Math.abs(cameraPitchDeg(-1, true) - (-90)) < 1e-9, "cameraPitchDeg(-1, true)");
  assert(Math.abs(cameraPitchDeg(-Math.sin(10 * Math.PI / 180), false) - (10)) < 1e-9, "cameraPitchDeg(-Math.sin(10 * Math.PI / 180), false)");   // Android 鏡頭朝上 10°
  assert(Math.abs(cameraPitchDeg(1.02, false) - (-90)) < 1e-9, "cameraPitchDeg(1.02, false)");                          // 加速度雜訊讓比值略超過 1
});
test("實測紀錄：警報與效能取樣記下鏡頭俯仰角，沒有感測器時留空", () => {
  const log = new FieldLog(memoryStorage());
  log.start();
  log.alert("停", "停", null, 10, -3.14);
  log.perf({ fps: 10, ms: 90, yolo: "wasm", depth: false, pitch: 2.06 });
  log.perf({ fps: 10, ms: 90, yolo: "wasm", depth: false });
  const lines = log.csv().split("\r\n");
  assert(lines[0].endsWith(",深度模型,鏡頭俯仰度,AI碰撞機率,觸發關卡,判斷方式"), lines[0]);
  assert(lines.some(l => l.includes(",警報,停,停,") && l.includes(",-3.1,")), lines.join("\n"));
  assert(lines.some(l => l.includes(",wasm,關,2.1,")), lines.join("\n"));
  assert(lines.some(l => l.endsWith(",wasm,關,,,,")), "沒有俯仰角時該欄留空");
});
test("實測紀錄（Heard It Come）：警報記下混合系統的 AI 碰撞機率、觸發關卡與判斷方式", () => {
  const log = new FieldLog(memoryStorage());
  log.start();
  log.alert("危險，正前方行人", "危險", { label: "行人", ttcSec: 2.2, hybrid: { p: 0.873, gate: "C 區：AI" } }, 10, 0);
  log.alert("停，左前方行人", "停", { label: "行人", ttcSec: 1.2 }, 10, 0);       // 沒有混合判斷（模型沒載入）
  const csv = log.csv();
  assert(csv.includes(",0.87,C 區：AI,混合"), csv);
  assert(csv.includes(",,,純數學"), csv);
});

export async function run(log, withModel) {
  let failed = 0;
  for (const [name, fn] of tests) {
    try { await fn(); log(`PASS ${name}`); } catch (e) { failed++; log(`FAIL ${name}：${e.message}`); }
  }
  if (withModel) {
    try { await modelTests(log); log("PASS 真實模型整合測試"); } catch (e) { failed++; log(`FAIL 真實模型整合測試：${e.message}`); }
  }
  log(`共 ${tests.length + (withModel ? 1 : 0)} 項，失敗 ${failed} 項`);
  return failed;
}
