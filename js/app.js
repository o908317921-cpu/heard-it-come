// 主程式：開鏡頭 → 每一幀交給偵測器 → 警報規則 → 語音／警示音／震動 → 畫框與面板。
// 全部在手機瀏覽器裡執行，不需要電腦、不需要 Python，影像也不會離開手機。
import { C, loadSettings, SETTINGS_OVERRIDES } from "./config.js";
import { riskColor, focalPx } from "./analysis.js";
import * as Motion from "./motion.js";
import { AlertEngine, frameSummary, sceneSummary } from "./alerts.js";
import { AudioOutput } from "./audio.js";
import { DepthWorker } from "./depth.js";
import { drawOverlay } from "./overlay.js";
import { qrSvg } from "./qr.js";
import { FieldLog } from "./fieldlog.js";
import { cameraPitchDeg } from "./motion.js";
// detector.js 要用的小檔先載好：Safari 不會重新下載「失敗過的內層檔案」，按開始後才失敗就得重新整理；在這裡失敗會自動重新整理（見 index.html）
import "./tracker.js";
import "./hybrid.js";
import "./scene.js";
// detector.js 與 yolo.js 會從 CDN 載入 ONNX Runtime，放到按下開始才載入：
// 寫在最上面的話，沒有網路時整個程式都載不起來，大按鈕按了沒反應，也沒有語音能說明原因
let HazardDetector = null, YoloSegmenter = null;

const $ = id => document.getElementById(id);
const video = $("video"), octx = $("overlay").getContext("2d");
const grab = document.createElement("canvas");
const gctx = grab.getContext("2d", { willReadFrequently: true });
const audio = new AudioOutput();
let yolo = null, depth = null, detector = null, engine = null;
let stream = null, running = false, wasHidden = false, loopTimer = null;
let runId = 0, inFlight = Promise.resolve(), starting = false;  // 每次開始／停止換編號，舊流程自動結束
let lastTracks = [], lastHazards = [], hasFrame = false, stopArmed = 0, stopTimer = null;
// 框要跟得上即時影像：辨識一幀要 0.1～0.3 秒，畫面卻是即時的。最新的辨識結果存在這裡，
// 每次螢幕更新時，依物體自己的速度＋手機轉動的速度，把框移到「現在」應該在的位置再畫
let overlayState = null, overlayRaf = 0, gyroLive = null, gyroLiveAt = -Infinity;
// 分成短句：可以在句子之間示範提示音，警報也能隨時打斷；很長的一句在部分瀏覽器會念到一半停掉
const GUIDE_STEPS = [
  "操作說明。請把手機直立固定在胸前，鏡頭朝向前方，螢幕保持開著。手機歪了會提醒，但鏡頭轉向左邊或右邊，系統不會發現，請定時確認。",
  "警示分三級。聽到「注意」，代表約 3 秒內可能撞上。聽到「危險」，代表約 2 秒。聽到「停」，代表快撞上了，請立刻停下。聽到「很近」，代表人或車就在身邊，但不一定會撞上。",
  "這是警示音，越急代表越近，長音最近。",
  () => { audio.demoAlarm(); return 1800; },
  "戴耳機時，警示音從物體那一側傳來。先試聽左邊。",
  () => { audio.demoSide(-1); return 900; },
  "再試聽右邊。",
  () => { audio.demoSide(1); return 900; },
  "如果左右相反，請把耳機對調。如果兩邊一樣大聲，請關掉手機的單聲道音訊。",
  "停在車子旁邊不動時，會改成每 3 秒一聲輕響，代表車子還在旁邊。",
  () => { audio.demoCalm(); return 700; },
  "這是系統還在運作的提示音，大約每 10 秒一聲。它不代表前方安全，沒有聲音也不代表安全。",
  () => { audio.statusTone(); return 700; },
  "這是暫時沒有偵測的提示音，聽到它代表目前沒有保護。",
  () => { audio.lostTone(); return 900; },
  "點一下畫面上的影像或警報文字，可以聽前方有什麼。",
  "前方看到紅燈、綠燈或斑馬線時會說一聲，但不判斷能不能過馬路。",
  "地面高低差只能提醒明顯的，坑洞看不到，請繼續使用導盲杖。",
];
const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);

// ---------- 使用者偏好：語速與提示方式，存在手機裡 ----------
const RATES = [["慢", 0.9], ["正常", C.SPEECH_RATE], ["快", 1.4], ["很快", 1.8]];   // 習慣螢幕閱讀器的人常用很快的語速
const MODES = { voice: "語音＋嗶聲", beep: "只有嗶聲" };   // 只有嗶聲：可分離演算法與語音提示的影響（報告研究限制二）
const prefs = { rate: 1, mode: "voice", fieldlog: false };
try { Object.assign(prefs, JSON.parse(localStorage.getItem("blindnav-prefs") || "{}")); } catch (e) { /* 無痕模式 */ }
if (!RATES[prefs.rate]) prefs.rate = 1;
if (!MODES[prefs.mode]) prefs.mode = "voice";
function savePrefs() {
  try { localStorage.setItem("blindnav-prefs", JSON.stringify(prefs)); } catch (e) { /* 無痕模式 */ }
  audio.rate = RATES[prefs.rate][1];
  $("rateBtn").textContent = "語速：" + RATES[prefs.rate][0];
  $("modeBtn").textContent = "提示：" + MODES[prefs.mode];
  $("logBtn").textContent = "實測紀錄：" + (prefs.fieldlog ? "開" : "關");
  $("logBtn").setAttribute("aria-pressed", String(!!prefs.fieldlog));
  document.body.classList.toggle("logging", !!prefs.fieldlog);
  const sum = fieldlog.summary();
  const ttcText = Object.entries(sum.ttc).filter(([, v]) => v.n).map(([k, v]) => `「${k}」${v.n} 次平均剩 ${v.mean} 秒`).join("、");
  $("logSummary").textContent = sum.alerts || sum.misses || sum.perfSamples
    ? `已記錄 ${sum.sessions} 場、約 ${sum.minutes} 分鐘：警報 ${sum.alerts} 句，標記誤報 ${sum.falseAlarms} 句（${sum.falseRate ?? 0}%），漏報 ${sum.misses} 次。`
      + (ttcText ? `碰撞警報發出時：${ttcText}。` : "")
      + (sum.perfSamples ? `平均每秒 ${sum.fps} 幀、每幀 ${sum.frameMs} ms（${sum.perfSamples} 次取樣）。` : "")
    : prefs.fieldlog ? "實測紀錄開啟：每句警報都會記在這支手機裡，偵測時可以按「標記誤報」「標記漏報」。" : "";
}
const fieldlog = new FieldLog();
// Heard It Come：混合系統的模型（約 60 KB）。載入失敗就照原本的數學判斷，偵測不會因此停擺
// 訊號很弱時連線會一直掛著不報錯：最多等 20 秒，不能讓「開始」永遠停在啟動中；這次沒載到，下次按開始再試
let hybridSpec = null, hybridLoading = null;
function loadHybrid() {
  if (hybridSpec) return Promise.resolve();
  if (hybridLoading) return hybridLoading;
  // 不用 AbortSignal.timeout：iOS 15 以前沒有，而這段在網頁一載入就執行，出錯的話整個 App 都打不開
  const late = new Promise((_, no) => setTimeout(() => no(new Error("等了 20 秒還沒下載完")), 20000));
  return hybridLoading = Promise.race([fetch("models/hybrid-model.json").then(r => (r.ok ? r.json() : null)), late])
    .then(s => { if (s?.model?.trees && s.const && s.calibrator) hybridSpec = s; })
    .catch(e => console.warn("AI 判斷模型沒有載入，先用純數學判斷", e)).finally(() => { hybridLoading = null; });
}
loadHybrid();
let fpsCount = 0, fpsT = performance.now(), fps = 0, lastPerfLog = 0, beepLogged = false, sceneSaying = [];   // sceneSaying：正在念、還沒念完的燈號／斑馬線
const shownWarnings = new Set();

// ---------- 陀螺儀：鏡頭轉動造成的畫面位移，從物體速度中扣掉 ----------
// 換算成畫面座標的「偏航、俯仰」角速度（rad/s），正值代表背景往右／往下移
let gyroSum = [0, 0], gyroCount = 0, lastFastTurn = -Infinity;
let tiltRatio = 0, tiltSince = null, lastTiltVoice = -Infinity, tiltGap = 20000, uprightSince = null, tiltTold = false;
let gravitySeen = false, gravityXY = [0, 0], rollBad = false, toldRoll = false;
// 用 ?.：訊號弱時可能拿到快取裡舊版的 motion.js，沒有這個功能就照原本的警示
const steps = Motion.StepSensor ? new Motion.StepSensor() : null;
const walkingNow = () => steps?.walking(performance.now()) ?? null;
// 鏡頭俯仰角（度）；沒有加速度計時為 null，紀錄與畫面就不寫
const pitchDeg = () => (gravitySeen ? cameraPitchDeg(tiltRatio, isIOS) : null);
function onMotion(e) {
  const a = e.accelerationIncludingGravity;
  if (a && a.z != null) {
    const n = Math.hypot(a.x, a.y, a.z);
    steps?.add(a, performance.now());
    if (n > 5) { tiltRatio = 0.9 * tiltRatio + 0.1 * a.z / n; gravityXY = [0.9 * gravityXY[0] + 0.1 * a.x / n, 0.9 * gravityXY[1] + 0.1 * a.y / n]; gravitySeen = true; }
  }
  const r = e.rotationRate;
  if (!r || r.beta == null || r.gamma == null) return;
  const raw = (screen.orientation && screen.orientation.angle) ?? window.orientation ?? 0;
  const angle = ((raw % 360) + 360) % 360;
  if (Math.hypot(r.beta, r.gamma) > C.OVERLAY_HIDE_TURN_DEG_S) {
    lastFastTurn = performance.now();
    if (!isIOS) $("overlay").style.visibility = "hidden";
  }
  const b = r.beta * Math.PI / 180, g = r.gamma * Math.PI / 180;
  const [yaw, pitch] = angle === 90 ? [b, -g] : angle === 270 ? [-b, g] : angle === 180 ? [-g, -b] : [g, b];
  gyroSum[0] += yaw; gyroSum[1] += pitch; gyroCount++;
  // 即時角速度（輕微平滑）：畫框時用，不能等到下一次辨識才知道手機轉了
  gyroLive = gyroLive && performance.now() - gyroLiveAt < 200 ? [0.5 * gyroLive[0] + 0.5 * yaw, 0.5 * gyroLive[1] + 0.5 * pitch] : [yaw, pitch];
  gyroLiveAt = performance.now();
}
let motionDenied = false;      // 使用者沒有允許動作感測器：手機拿歪不會提醒、晃動補償只剩背景比對，要說出來
async function enableGyro() {
  motionDenied = false;
  try {
    // iPhone 必須在使用者點擊時取得權限
    if (window.DeviceMotionEvent && typeof DeviceMotionEvent.requestPermission === "function") {
      if (await DeviceMotionEvent.requestPermission() !== "granted") { motionDenied = true; return; }
    }
    window.addEventListener("devicemotion", onMotion);
  } catch (e) { /* 沒有陀螺儀時改用背景位移比對 */ }
}
// 看不到畫面的人不知道鏡頭對著哪裡：要說清楚往哪邊調，調好也要告訴他；一直沒調整就愈說愈少
setInterval(() => {
  if (!running || !everAlive) { tiltSince = null; return; }
  const now = performance.now();
  const pitchBad = Math.abs(tiltRatio) >= 0.6, roll = gravitySeen ? Motion.cameraRollDeg?.(...gravityXY, screen.orientation?.angle ?? window.orientation ?? 0) ?? 0 : 0;
  rollBad = !pitchBad && roll > (rollBad || tiltTold ? C.ROLL_OK_DEG : C.ROLL_WARN_DEG);      // 朝天或朝地時量不準左右歪，先提醒前後
  if (!pitchBad && !rollBad) {
    tiltSince = null;
    if (uprightSince == null) uprightSince = now;
    if (tiltTold && now - uprightSince >= 1000 && !audio.speaking()) { tiltTold = false; audio.say("方向好了", 0); }
    if (now - uprightSince >= 30000) tiltGap = 20000;
    return;
  }
  uprightSince = null;
  if (tiltSince == null) tiltSince = now;
  if (now - tiltSince >= 3000 && (now - lastTiltVoice >= tiltGap || pitchBad && toldRoll) && !audio.speaking()) {      // 正在念別句時會被丟掉，卻記成念過了：等念完再說
    lastTiltVoice = now; tiltTold = true; toldRoll = rollBad;      // 剛說過左右歪，不能擋住更嚴重的朝天、朝地
    tiltGap = Math.min(tiltGap * 3, 300000);
    // 螢幕朝上時鏡頭朝地；iPhone 回報的 z 正負號跟 Android 相反
    const cameraDown = isIOS ? tiltRatio < 0 : tiltRatio > 0;
    audio.say(rollBad ? "手機歪向一邊，請把手機扶正" : cameraDown ? "鏡頭朝向地面，請把手機立起來" : "鏡頭朝向天空，請把手機往下壓", 0);
  }
}, 500);
function takeGyro() {
  if (!gyroCount) return null;
  const v = [gyroSum[0] / gyroCount, gyroSum[1] / gyroCount];
  gyroSum = [0, 0]; gyroCount = 0;
  return v.every(x => Number.isFinite(x) && Math.abs(x) < 50) ? v : null;
}

// ---------- 鏡頭監看：來電或其他 App 搶走鏡頭時，畫面會停住但不會有任何錯誤 ----------
let lastVideoTime = -1, lastVideoChange = 0, cameraRestarting = false, videoFrozen = false;
const CAMERA_OPTIONS = { video: { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false };
function cameraLive() {      // 被搶走時軌道會結束或靜音，畫面變全黑
  const track = stream && stream.getVideoTracks()[0];
  return !!track && track.readyState === "live" && !track.muted;
}
setInterval(async () => {
  const now = performance.now();
  if (!running || document.hidden) { lastVideoChange = now; return; }
  if (cameraLive() && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    lastVideoChange = now;
    if (videoFrozen) {
      videoFrozen = false;
      lastResultAt = now;
      // 中斷期間物體都動過了，幀率統計也不算數
      inFlight.catch(() => {}).then(() => { if (running) { detector?.reset(); engine = new AlertEngine(); } });
    }
    return;
  }
  if (now - lastVideoChange < 2500) return;
  videoFrozen = true;      // 要不要說、怎麼說，統一由下面的 protectionState 決定
  audio.beep = null;
  hasFrame = false;
  if (cameraRestarting) return;
  cameraRestarting = true;
  try {
    // 系統可能一直不回應：最多等 15 秒就放棄，下一輪再試；晚到的鏡頭要關掉，不能兩個一起佔著
    const asked = navigator.mediaDevices.getUserMedia(CAMERA_OPTIONS);
    let late = false;
    asked.then(s => { if (late) s.getTracks().forEach(t => t.stop()); }, () => {});
    const fresh = await Promise.race([asked, new Promise((_, no) => setTimeout(() => { late = true; no(new Error("鏡頭沒有回應")); }, 15000))]);
    if (running) {
      if (stream) stream.getTracks().forEach(t => t.stop());
      stream = fresh;
      video.srcObject = fresh;
      video.play().catch(() => {});      // 不等它：省電模式時可能一直不回應，有沒有畫面由上面的 currentTime 判斷
    } else {
      fresh.getTracks().forEach(t => t.stop());
    }
  } catch (e) { /* 下一輪再試 */ }
  cameraRestarting = false;
}, 1000);

// ---------- 狀態列與面板 ----------
function setConn(state, text) {
  const c = $("conn");
  c.className = "pill " + state;
  c.lastElementChild.textContent = text;
}
function setBanner(kind, text) {
  const b = $("banner");
  b.className = kind;
  if (b.textContent !== text) b.textContent = text;
}
// 載入進度條（0～100，不顯示百分比）：畫面上的條有自己的節奏，平滑地追真正的進度 at；等待時慢慢靠近 cap，不會停住不動；最後加速跑滿。
// 只前進不後退，也不會在真的準備好之前跑滿；純粹是畫面，不會拖慢載入。不給文字就收起來，下次從頭開始
let loadTimer = null, loadAt = 0, loadCap = 0;
function setLoading(text, at = 0, cap = at) {
  const bar = $("loadBar");
  $("loading").hidden = !text;
  if (!text) { clearInterval(loadTimer); loadTimer = null; bar.value = loadAt = loadCap = 0; return; }
  $("loadStep").textContent = text;
  loadAt = Math.max(loadAt, at); loadCap = Math.max(loadCap, cap, loadAt);
  if (!loadTimer) loadTimer = setInterval(() => {
    bar.value += bar.value < loadAt ? Math.max(0.4, (loadAt - bar.value) * 0.2) : (loadCap - bar.value) * 0.004;
    if (bar.value >= 100) { clearInterval(loadTimer); setTimeout(() => { if (loadAt >= 100) setLoading(null); }, 250); }
  }, 50);
}
function setBar(id, ratio, color) {
  const f = $(id).firstElementChild;
  f.style.width = (Math.max(0, Math.min(1, ratio)) * 100) + "%";
  f.style.backgroundColor = color;
}
function setValue(id, text, color) { const e = $(id); e.textContent = text; e.style.color = color || ""; }
function setupTicks() {
  const put = (id, ratios) => {
    const bar = $(id);
    bar.querySelectorAll(".tick").forEach(t => t.remove());
    for (const r of ratios) {
      const t = document.createElement("i");
      t.className = "tick";
      t.style.left = (r * 100) + "%";
      bar.appendChild(t);
    }
  };
  put("speedBar", [C.SPEED_FAST_M_S / C.SPEED_GAUGE_MAX_M_S]);
  put("probBar", [C.PROBABILITY_ORANGE_PCT / 100, C.PROBABILITY_RED_PCT / 100]);
  put("distBar", [C.PROXIMITY_ORANGE_RATIO / C.PROXIMITY_FULL_RATIO, C.PROXIMITY_RED_RATIO / C.PROXIMITY_FULL_RATIO]);
}

function updatePanel(summary, update, staticHazards) {
  const sp = summary.fastest;
  if (sp) {
    const fast = sp.ms >= C.SPEED_FAST_M_S, c = C.LEVEL_COLORS[fast ? "ORANGE" : "GREEN"];
    setBar("speedBar", (sp.ms ?? 0) / C.SPEED_GAUGE_MAX_M_S, c);
    setValue("speedValue", sp.ms == null ? "--" : `${sp.ms.toFixed(1)} m/s`, fast ? c : "");
    $("speedDetail").textContent = `${sp.label}｜${sp.ms == null ? "測量中" : sp.ms < C.GROUND_MIN_SPEED_M_S ? "幾乎沒動" : sp.lateral ? "橫越" : sp.receding ? "遠離中" : "靠近中"}`;
  } else {
    setBar("speedBar", 0, C.LEVEL_COLORS.GREEN); setValue("speedValue", "--"); $("speedDetail").textContent = "尚無偵測物體";
  }
  const r = summary.highest;
  if (r) {
    const c = riskColor(r.probability);
    setBar("probBar", r.probability / 100, c);
    setValue("probValue", Math.round(r.probability) + "%", r.probability >= C.PROBABILITY_ORANGE_PCT ? c : "");
    $("probDetail").textContent = [r.label, r.ttc != null ? `約 ${r.ttc.toFixed(1)} 秒後撞上` : r.reason].filter(Boolean).join("｜");
  } else {
    setBar("probBar", 0, C.LEVEL_COLORS.GREEN); setValue("probValue", "--"); $("probDetail").textContent = "尚無碰撞風險";
  }
  const p = summary.nearest, hz = staticHazards[0];
  if (hz && !(p && p.distanceM <= hz.distanceM)) {      // 障礙物比人車近：上面亮著「前方障礙物」，這裡不能寫 10 公尺外的行人
    setBar("distBar", 1, C.LEVEL_COLORS.RED);
    setValue("distValue", Number.isFinite(hz.distanceM) ? `${hz.distanceM.toFixed(1)} 公尺` : "很近", C.LEVEL_COLORS.RED);
    $("distDetail").textContent = [hz.label, C.DIRECTION_TEXT[hz.horizontalPosition]].filter(Boolean).join("｜");
  } else if (p) {
    const c = C.ALERT_COLORS[p.level];     // 和框同一個顏色：同一個人不能框是綠的、這裡是紅的
    setBar("distBar", p.fill, c);
    setValue("distValue", Number.isFinite(p.distanceM) ? `${p.distanceM.toFixed(1)} 公尺` : C.PROXIMITY_TEXT[p.proximity], c);
    $("distDetail").textContent = [p.label, C.DIRECTION_TEXT[p.direction]].filter(Boolean).join("｜");
  } else {
    setBar("distBar", 0, C.LEVEL_COLORS.GREEN); setValue("distValue", "--"); $("distDetail").textContent = "尚無偵測物體";
  }
  // 字條用 bannerOn：前方已經沒有東西時很快收掉（語音的解除判斷另用 alarmOn）
  const staticText = update.bannerOn.static && (staticHazards[0] ? staticHazards[0].label : "前方障礙");
  const texts = [update.bannerOn.ttc && "即將撞上", staticText, update.bannerOn.proximity && "物體過近", update.bannerOn.speed && "速度過快"].filter(Boolean);
  if (texts.length) setBanner("red", "⚠ " + texts.join("、"));
  else if (update.cameraBlocked) setBanner("warn", C.CAMERA_BLOCKED_TEXT);
  else if (update.lowLight) setBanner("warn", C.LOW_LIGHT_TEXT);
  else if (update.lowFps) setBanner("warn", C.LOW_FPS_TEXT);
  else setBanner("", "目前沒有警報");
}

function depthStatus() {
  if (!depth) return "深度：關閉";
  if (depth.error) return "深度：停用";
  if (!depth.ready) return `深度：載入中 ${Number.isFinite(depth.progress) ? Math.round(depth.progress * 100) + "%" : ""}`;
  return `深度 ${Math.round(depth.lastMs)} ms`;
}

let depthSlowWarned = false, depthReadyTold = true;
function showWarnings() {
  if (depth && depth.ready && !depthReadyTold) {
    depthReadyTold = true;
    audio.say("頭上障礙的偵測已經開始", 0);
  }
  // 深度模型卡住時不會有任何錯誤，結果只是一直沒回來
  if (depth && !depthSlowWarned && depth.busy && performance.now() - depth.busySince > 3 * C.DEPTH_MAX_AGE_SEC * 1000) {
    depthSlowWarned = true;
    audio.say("這支手機算得比較慢，頭上的障礙可能偵測不到", 0);
  }
  // 連續好幾次超過期限：結果用不到，等於沒有頭上障礙偵測，要讓使用者知道
  if (depth && !depthSlowWarned && depth.slowRuns >= 3) {
    depthSlowWarned = true;
    audio.say("這支手機算得比較慢，頭上的障礙可能偵測不到", 0);
  }
  if (depth && depth.error && !shownWarnings.has(depth.error)) {
    shownWarnings.add(depth.error);
    console.warn(depth.error);
    audio.say(C.STATIC_UNAVAILABLE_TEXT, 1, true);
  }
}

// ---------- 保護狀態：使用者現在到底有沒有被保護，只由這裡決定要說什麼 ----------
const NO_RESULT_MS = 2500;        // 這麼久沒有新結果：算「暫時沒有偵測」，先響提示音
const LOST_VOICE_AFTER_MS = 3000; // 持續這麼久才開口，短暫卡頓不打擾使用者
const LOST_TONE_MS = 3000;        // 沒有偵測時，每隔這麼久響一次提示音
const LOST_TEXT = {
  camera: "鏡頭中斷，目前沒有偵測，正在重新開啟",
  stalled: "辨識暫時卡住，目前沒有偵測",
};
const LOW_MEMORY_DAYS = 7;        // 手機可能只是剛好開太多 App：省記憶體模式過幾天後再試一般模式
let lastReport = 0;
let everAlive = false, resumePending = false, cameraBlocked = false, frontCamera = false, gpuFallbackTried = false, engineBroken = false;
let lastResultAt = 0, lastStartVoice = 0;
let lostSince = null, toldLost = false, lastLostVoice = -Infinity, lostVoiceGap = 30000, lastLostTone = -Infinity;
function protectionState() {
  if (!running || document.hidden) return "paused";
  if (videoFrozen) return "camera";
  if (!everAlive) return "starting";
  return performance.now() - lastResultAt <= NO_RESULT_MS ? "ok" : "stalled";
}
setInterval(() => {
  const state = protectionState(), now = performance.now();
  audio.paused = state !== "ok" || cameraBlocked;     // 系統真的在看的時候，才響「系統正常」的提示音
  if (state === "paused") { lostSince = null; return; }
  if (state === "ok") {
    if (lostSince != null) {
      lostSince = null;
      setConn("ok", "偵測中");
      if (toldLost) { toldLost = false; audio.say(C.RESUME_TEXT, 3, true); }   // 有說斷才說恢復，一閃而過的卡頓完全不出聲
    }
    if (now - lastLostVoice >= 120000) lostVoiceGap = 30000;
    return;
  }
  if (state === "starting") {
    if (now - lastStartVoice < 12000) return;
    lastStartVoice = now;
    audio.say("還在載入，請稍候", 0, true);
    return;
  }
  if (lostSince == null) {
    lostSince = now;
    audio.beep = null;
    clearPicture();
    setConn("bad", state === "camera" ? "鏡頭中斷" : "辨識卡住");
  }
  setBanner("lost", LOST_TEXT[state]);   // 「沒有保護」要和光線不足等一般提醒（warn）分得出來
  if (now - lastLostTone >= LOST_TONE_MS) {
    lastLostTone = now;
    if (audio.enabled) audio.lostTone();
    if (navigator.vibrate) navigator.vibrate([120, 100, 120]);
  }
  // 持續才開口；之後愈說愈少，提示音會一直響，不必靠語音一直講
  if (now - lostSince >= LOST_VOICE_AFTER_MS && now - lastLostVoice >= lostVoiceGap) {
    lastLostVoice = now; toldLost = true; lostVoiceGap = Math.min(lostVoiceGap * 2, 120000);
    audio.say(LOST_TEXT[state], 3, true);
  }
}, 250);

// ---------- 分析迴圈：處理完一幀才拿下一幀，手機較慢時自動降幀，不會越積越延遲 ----------
class AnalysisStuck extends Error {
  constructor() { super("辨識沒有回應"); }
}

// 只算畫面看得到的時間：切換 App、講電話時瀏覽器本來就會暫停運算，不能當成卡住
function withWatchdog(promise) {
  return new Promise((resolve, reject) => {
    let visibleMs = 0;
    const tick = setInterval(() => {
      if (!document.hidden) visibleMs += 1000;
      if (visibleMs >= C.ANALYSIS_TIMEOUT_MS) { clearInterval(tick); reject(new AnalysisStuck()); }
    }, 1000);
    promise.then(v => { clearInterval(tick); resolve(v); }, e => { clearInterval(tick); reject(e); });
  });
}

let frameErrors = 0;      // 連續幾格出錯
async function loop(id) {
  if (!running || id !== runId) return;
  const started = performance.now();
  try {
    if (video.readyState >= 2 && video.videoWidth && !document.hidden && !videoFrozen && cameraLive()) {   // 斷掉後的黑畫面不能拿去判斷「太暗」
      inFlight = processFrame(started / 1000, id);
      await withWatchdog(inFlight);
      frameErrors = 0;
    }
  } catch (e) {
    const wasGpu = yolo?.backend === "webgpu";
    if (e instanceof AnalysisStuck) {
      // 卡住的模型不能再用，也不能讓下一次開始一直等它（就算已經按了停止也要清掉）
      inFlight = Promise.resolve();
      yolo = null;
      detector = null;
    }
    if (id !== runId) return;   // 已經按了停止，這一幀的錯誤不用管
    console.error(e);
    // 偶爾一格出錯（切換鏡頭的瞬間等）：再試下一格，不能讓保護整個停掉；連續三格都錯才往下處理
    if (!(e instanceof AnalysisStuck) && ++frameErrors < 3) { loopTimer = setTimeout(() => loop(id), 200); return; }
    // 顯示晶片出問題（手機記憶體不夠、驅動程式錯誤）不要直接放棄：改用 CPU 繼續，慢一點也比沒有保護好
    if (wasGpu && !gpuFallbackTried && YoloSegmenter) {
      gpuFallbackTried = true; frameErrors = 0;
      audio.say("顯示晶片出了問題，改用比較慢的方式繼續偵測", 3, true);
      try {
        yolo = await YoloSegmenter.loadWasm();
        detector = new HazardDetector(yolo, depth);
        detector.useHybrid(hybridSpec);
        detector.reset();
        engine = new AlertEngine();
        $("notice").textContent = "顯示晶片出了問題，已改用 CPU 繼續偵測，警報可能較晚。";
        if (running && id === runId) loopTimer = setTimeout(() => loop(id), 0);
        return;
      } catch (e2) {
        console.error(e2);
      }
    }
    const message = "分析時發生錯誤，偵測已停止：" + (e.message || e);
    stopAll();
    $("startError").textContent = message + "。按開始可以再試一次。";
    audio.say("辨識發生問題，偵測已停止，目前沒有偵測。按開始可以再試一次。", 4, true);
    return;
  }
  if (!running || id !== runId) return;
  const elapsed = performance.now() - started;
  loopTimer = setTimeout(() => loop(id), Math.max(0, 1000 / C.MAX_FPS - elapsed));
}

// 把最新的辨識結果推算到現在再畫：位移 =（物體自己的速度 + 手機轉動造成的畫面移動）× 經過的時間。
// 手機轉動優先用陀螺儀的即時讀數（每秒幾十次），沒有陀螺儀時用上一幀背景比對的結果
function shiftBox([x1, y1, x2, y2], dx, dy) { return [x1 + dx, y1 + dy, x2 + dx, y2 + dy]; }
let lastOverlayDraw = 0;
function renderOverlay(t) {
  overlayRaf = 0;
  if (!(overlayState && running) && !(isIOS && stream)) return;
  overlayRaf = requestAnimationFrame(renderOverlay);
  if (t - lastOverlayDraw < C.OVERLAY_MIN_FRAME_MS) return;   // 慢手機不要每次螢幕更新都畫：運算要留給辨識
  if (overlayState) { paintOverlay(); return; }
  // iPhone 載入中還沒有辨識結果：先只畫鏡頭畫面（原因見 paintOverlay）
  lastOverlayDraw = t;
  const { videoWidth: w, videoHeight: h } = video, canvas = octx.canvas;
  if (!w) return;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  octx.drawImage(video, 0, 0, w, h);
}
// 每次辨識完一定畫一次；螢幕更新被瀏覽器放慢時（省電模式、視窗被擋住），框也不會比辨識還少更新
function paintOverlay() {
  const s = overlayState;
  if (!s) return;
  lastOverlayDraw = performance.now();
  const dt = Math.min(C.OVERLAY_MAX_EXTRAPOLATE_SEC, Math.max(0, (performance.now() - s.capturedAt) / 1000));
  let [cvx, cvy] = s.cameraV;
  if (gyroLive && performance.now() - gyroLiveAt < 200) {
    const f = focalPx(s.w, s.h) * C.GYRO_GAIN;
    [cvx, cvy] = [f * gyroLive[0], f * gyroLive[1]];
  }
  const tracks = s.tracks.map(tr => {
    const dx = ((tr.vx || 0) + cvx) * dt, dy = ((tr.vy || 0) + cvy) * dt;
    return {
      ...tr, box: shiftBox(tr.box, dx, dy),
      mask: tr.mask && !tr.mask.boxOnly ? { ...tr.mask, x: tr.mask.x + dx, y: tr.mask.y + dy } : tr.mask,
      predictedPoint: tr.predictedPoint ? [tr.predictedPoint[0] + dx, tr.predictedPoint[1] + dy] : tr.predictedPoint,
    };
  });
  // 靜態障礙不會自己動，只跟著手機轉動移動
  const staticHazards = s.staticHazards.map(hz => ({ ...hz, box: shiftBox(hz.box, cvx * dt, cvy * dt) }));
  // iPhone 的影片圖層尺寸有時沒跟上，預覽被壓扁、上下多出黑邊、框對不上（12/25 實機截圖）：直接畫辨識讀取的同一個來源。轉太快時只留畫面不畫框
  const turning = isIOS && performance.now() - lastFastTurn < 300;
  drawOverlay(octx, s.w, s.h, turning ? [] : tracks, { pathCenterX: s.pathCenterX, staticHazards: turning ? [] : staticHazards, lights: turning ? [] : s.lights, frame: isIOS ? video : null });
}

async function processFrame(now, id) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const k = Math.min(1, C.MAX_FRAME_SIDE / Math.max(vw, vh));
  const w = Math.round(vw * k), h = Math.round(vh * k);
  if (grab.width !== w || grab.height !== h) {
    // 手機旋轉：畫面尺寸與所有物體的位置都變了，舊軌跡不能用，否則框大小一跳就被當成有東西衝過來
    if (grab.width > 1 && hasFrame) { detector.reset(); engine = new AlertEngine(); }
    grab.width = w; grab.height = h;
    $("stage").style.aspectRatio = `${vw} / ${vh}`;
    $("stage").style.setProperty("--ar", vw / vh);   // 直拿時影像寬度依剩下的高度算（index.html 的 #stage）
  }
  const capturedAt = performance.now();     // 這一幀的拍攝時間：框要從這裡往後推算
  gctx.drawImage(video, 0, 0, w, h);
  const frame = { canvas: grab, imageData: gctx.getImageData(0, 0, w, h), width: w, height: h };

  const procStart = performance.now();
  detector.tiltOk = Math.abs(tiltRatio) <= C.STEP_MAX_TILT;
  detector.pitchDeg = pitchDeg();
  const mine = detector, tracks = await mine.process(frame, now, takeGyro());
  const procMs = performance.now() - procStart;
  if (!running || id !== runId || mine !== detector) return;   // 等待辨識時已經按了停止，或這一幀已被判定卡住、換了新的偵測器
  const staticHazards = detector.staticHazards;
  lastTracks = tracks.filter(tr => !tr.isPredicted); lastHazards = staticHazards; hasFrame = true;
  lastResultAt = performance.now();
  // 真的算出第一幀才說準備好；真的又有結果才說恢復，不能說了卻其實還沒恢復
  if (!everAlive) {
    everAlive = true;
    setLoading("準備好了", 100);
    try { localStorage.removeItem("blindnav-loading"); } catch (e) { /* 無痕模式 */ }
    setConn("ok", "偵測中");
    announceReady();
  }
  else if (resumePending) audio.say(C.RESUME_TEXT, 3, true);
  resumePending = false;
  const update = engine.update(tracks, now, audio.alarmSpeaking(),
    { brightness: detector.brightness, blank: detector.blank, frameWidth: w, staticHazards, walking: walkingNow() });

  // 分析已暫停時不能繼續響舊的警示音（這一幀可能是暫停前就開始算的）
  // 語音也一樣：「偵測已暫停」剛念完又喊「停」，使用者會以為還有保護
  const paused = videoFrozen || document.hidden;
  audio.beep = paused ? null : update.beep;
  audio.beepPan = update.beepPan;
  if (update.hush) audio.hush();   // 前方已經沒有危險：念到一半的警報不要再念完
  cameraBlocked = update.cameraBlocked;
  // 「只有嗶聲」模式不念物體警報，光線不足等系統提醒（優先順序 0）照念；「停」攸關安全，一定要念
  // 「警報解除」也不念：這個模式根本沒念過警報
  // 紅綠燈、斑馬線是輔助功能（研究主體是碰撞時間）：只在「語音＋嗶聲」模式念；
  // 碰撞或靠近的警示音在響、這一幀有警報、或正在念警報時都不念，不能蓋過或延後「注意／危險／停」
  const alarmBusy = update.beep || update.speech.some(([, pri]) => pri >= C.SPEECH_PRIORITY.speed) || audio.speakingPri > 0;
  const sceneLines = prefs.mode === "voice" && !alarmBusy ? detector.sceneSpeech.map(cue => [cue.text, C.SPEECH_PRIORITY.scene]) : [];
  if (alarmBusy || paused) detector.scene.unsaid(detector.sceneSpeech);
  // 燈號念到一半被警報打斷、或排不進去：也算沒念過
  if (sceneSaying.length && audio.enabled && audio.currentUtterance?.pri !== C.SPEECH_PRIORITY.scene) { detector.scene.unsaid(sceneSaying); sceneSaying = []; }
  const said = paused ? [] : update.speech.concat(sceneLines);
  for (const [text, pri] of said) {
    // 紀錄和有沒有念無關：「只有嗶聲」模式不念「注意／危險」，但警報是真的發了，不記的話實測數據會少一大半
    if (prefs.fieldlog && pri > 0) fieldlog.alert(text, alertKind(text, pri), alertTarget(tracks, text), fps, pitchDeg());
    if (prefs.mode !== "voice" && !((pri === 0 && text !== C.CLEAR_TEXT) || pri >= 4)) continue;
    if ([C.CAMERA_BLOCKED_TEXT, C.LOW_LIGHT_TEXT, C.LOW_FPS_TEXT].includes(text)) audio.sayUntilHeard(text, pri);
    else if (pri === C.SPEECH_PRIORITY.scene) { sceneSaying = detector.sceneSpeech; audio.say(text, pri, false, () => { sceneSaying = []; }); }
    else audio.say(text, pri);
  }
  // 開始嗶、卻沒有對應句子的警報也記一筆，陪走的人按「標記誤報」才標得到它
  if (prefs.fieldlog && audio.beep && !beepLogged && !said.some(([, pri]) => pri > 0)) fieldlog.alert("（只有嗶聲）", "嗶聲", alertTarget(tracks), fps, pitchDeg());
  beepLogged = !!audio.beep;
  for (const [text, dir] of update.alerts) {
    console.info("[警報]", text, dir ? C.DIRECTION_TEXT[dir] : "");
    window.blindnavLog?.("alert", { text, dir, tracks: tracks.slice(0, 6).map(tr => [tr.rawLabel, tr.box, Number.isFinite(tr.ttcSec) ? +tr.ttcSec.toFixed(1) : null, tr.proximityLevel]) });
  }

  // 畫面用鏡頭的即時影像（順）；框由 renderOverlay 在每次螢幕更新時推算到現在的位置。手機轉得太快時仍先不畫
  overlayState = { w, h, tracks, staticHazards, lights: detector.scene.lights, capturedAt, pathCenterX: detector.cameraMotion.pathCenterX,
    cameraV: [detector.cameraMotion.vx, detector.cameraMotion.vy] };
  paintOverlay();
  if (!overlayRaf) overlayRaf = requestAnimationFrame(renderOverlay);
  if (!isIOS) $("overlay").style.visibility = performance.now() - lastFastTurn < 300 ? "hidden" : "visible";
  updatePanel(frameSummary(tracks), update, staticHazards);
  showWarnings();

  // 診斷：每 3 秒回報一次目前看到什麼（數字與類別，沒有影像）
  if (performance.now() - lastReport > 3000) {
    lastReport = performance.now();
    window.blindnavLog?.("frame", { backend: yolo.backend, size: yolo.size, w, h, video: `${vw}x${vh}`, fps: +fps.toFixed(1), detectMs: Math.round(detector.lastDetectMs),
      depthMs: depth ? Math.round(depth.lastMs) : null, depthReady: depth?.ready ?? null, brightness: Math.round(detector.brightness),
      tracks: tracks.slice(0, 12).map(tr => ({ id: tr.trackId, c: tr.rawLabel, box: tr.box, occ: +tr.occupancyRatio.toFixed(3), d: Number.isFinite(tr.distanceM) ? +tr.distanceM.toFixed(1) : null,
        ttc: Number.isFinite(tr.ttcSec) ? +tr.ttcSec.toFixed(1) : null, zone: tr.inCollisionZone, course: tr.onCourse, level: tr.proximityLevel, pred: !!tr.isPredicted, risk: Math.round(tr.collisionProbability) })),
      hazards: staticHazards.map(h => h.label), said: update.speech.map(s => s[0]) });
  }
  fpsCount++;
  const t = performance.now();
  if (t - fpsT >= 1000) { fps = fpsCount * 1000 / (t - fpsT); fpsCount = 0; fpsT = t; }
  // 實驗四：實測紀錄開著時，每 FIELDLOG_PERF_SEC 秒記一次幀率與每幀耗時
  if (prefs.fieldlog && fps > 0 && t - lastPerfLog >= C.FIELDLOG_PERF_SEC * 1000) {
    fieldlog.perf({ fps, ms: procMs, yolo: yolo.backend, depth: !!depth?.ready, pitch: pitchDeg(), focal: detector.measuredFocal });
    lastPerfLog = t;
  }
  const motion = { gyro: "陀螺儀", flow: "背景比對", "gyro+flow": "陀螺儀＋背景比對" }[detector.cameraMotion.source];
  $("stats").textContent = `${fps.toFixed(1)} FPS · 每幀 ${procMs.toFixed(0)} ms · YOLO ${yolo.backend.toUpperCase()} `
    + `${detector.lastDetectMs.toFixed(0)} ms · ${depthStatus()}` + (motion ? ` · 晃動補償：${motion}` : "")
    + (pitchDeg() != null ? ` · 鏡頭俯仰 ${pitchDeg().toFixed(1)}°` : "")
    + ({ true: " · 走動中", false: " · 停著" }[walkingNow()] ?? "")
    + (detector.measuredFocal ? ` · 量到的焦距 ${detector.measuredFocal.toFixed(0)}（目前用 ${C.AUTO_FOCAL ? "量到的" : C.CAMERA_FOCAL_LENGTH_PX}）` : "")
    + (detector.hybrid ? " · 判斷：AI 混合" : " · 判斷：純數學（AI 模型未載入）");
}

// ---------- 載入模型（第一次約 20～50 MB，之後從瀏覽器快取讀取）----------
// 進度條的分配：程式檔到 5、下載辨識模型到 70、準備模型到 85、（有顯示晶片時）頭上障礙模型到 99、第一格算出來才是 100
let yoloLoading = null;
async function loadModels(id) {
  if (yolo) return;
  setConn("wait", "載入中…");        // 下載到一半按停止又重新開始時，會接上原本的下載，不會再跑一次 loadYolo
  setBanner("idle", "載入中…");
  setLoading("正在準備", 0, 5);
  if (!yoloLoading) yoloLoading = loadYolo(id).finally(() => { yoloLoading = null; });
  await yoloLoading;
}
async function loadYolo(id) {
  // 程式檔下載失敗一次很常見（訊號差）：自己再試兩次，不要叫使用者重按
  let modules;
  for (let left = 2; !modules; left--) {
    try {
      await import("./ort.js");     // 由內往外一個一個載：當成內層檔案失敗的話 Safari 不會再下載
      const yoloFile = await import("./yolo.js");
      modules = [await import("./detector.js"), yoloFile];
    }
    catch (e) { if (!left || !starting) throw e; await new Promise(ok => setTimeout(ok, 1500)); }
  }
  HazardDetector = modules[0].HazardDetector;
  YoloSegmenter = modules[1].YoloSegmenter;
  if (starting) setLoading("正在下載", 5, 13);
  // 第一次下載可能要一兩分鐘，看不到進度條的人要用聽的才知道還在動
  let percent = null;
  const tick = setInterval(() => {
    if (!starting) return;     // 已經按了停止，不要再報進度（重新開始後要繼續報）
    audio.say(percent >= 100 ? "下載好了，正在準備" : "還在下載，請稍候", 0);
  }, 15000);
  try {
    yolo = await YoloSegmenter.load(p => {
      if (Number.isFinite(p)) {
        percent = Math.round(p * 100);
        if (!starting) return;
        if (percent >= 100) setLoading("正在準備", 70, 85); else setLoading("正在下載", 5 + p * 65, Math.min(70, 13 + p * 65));
      }
    });
  } finally {
    clearInterval(tick);
  }
}

// ---------- 啟動／停止（iPhone 規定聲音必須在使用者點擊後才能播放）----------
let wakeLock = null;
const SCREEN_MAY_LOCK = "這支手機可能會自動鎖定螢幕，螢幕一關偵測就會停止，請把自動鎖定關閉。";
let wakeLockAsk = null;
function requestWakeLock() {      // 開始時會要兩次：同時只留一個，不然停止時放不掉第一個，螢幕一直亮著耗電
  if (wakeLock && !wakeLock.released) return;
  return wakeLockAsk ??= askWakeLock().finally(() => { wakeLockAsk = null; });
}
async function askWakeLock() {
  try {
    wakeLock = await navigator.wakeLock?.request("screen");
    if (!running && !starting) { wakeLock?.release().catch(() => {}); return; }      // 還沒要到就已經按了停止
    // 省電模式等原因可能讓系統收回：螢幕一關偵測就停，要馬上要回來
    wakeLock?.addEventListener("release", () => { if (running && !document.hidden) requestWakeLock(); });
  } catch (e) {
    // 用到一半才開省電模式：原本要到的被收回、又要不回來，要說一次
    if (wakeLock && running && !document.hidden) audio.say(SCREEN_MAY_LOCK, 1, true);
    wakeLock = null;
  }
}

// iPhone 切換 App 或鎖定螢幕時鏡頭一定會停；回到頁面時重新取得常亮並用語音告知已恢復
document.addEventListener("visibilitychange", () => {
  if (!running && !starting) return;
  if (document.visibilityState === "hidden") {
    wasHidden = true;
    audio.beep = null;
    audio.stopSteps();
    audio.say("偵測已暫停，回到這個網頁才會繼續", 3, true);
    return;
  }
  requestWakeLock();
  video.play().catch(() => {});
  audio.ctx?.resume();
  if (wasHidden) {
    wasHidden = false;
    // 暫停期間物體都動過了，舊軌跡繼續用會算出錯誤的速度與 TTC
    hasFrame = false;
    lastResultAt = lastVideoChange = performance.now();
    resumePending = everAlive;
    inFlight.catch(() => {}).then(() => { if (running) { detector?.reset(); engine = new AlertEngine(); } });
  }
});

function startErrorText(e) {
  if (e.message === "insecure") return "這個網址不能使用鏡頭，網址必須是 https 開頭。";
  if (e.name === "NotAllowedError") return "相機權限被拒絕。請到瀏覽器的網站設定開啟相機，再重新整理這個網頁。";
  if (e.name === "NotFoundError" || e.name === "OverconstrainedError") return "這支手機找不到可以使用的鏡頭。";
  if (e.name === "NotReadableError") return "鏡頭正被其他 App 使用。請關閉那個 App，再按一次開始。";
  if (e.name === "ModelLoadError") return navigator.onLine === false
    ? "手機沒有網路，第一次使用要下載辨識模型。連上網路後再按一次開始。"
    : "辨識模型載入失敗。請確認網路後，再按一次開始。";
  return "無法開啟鏡頭，請重新整理網頁再試一次。";
}
// 第一幀算出來才念：有些手機要等好幾秒，還沒開始看就說準備好，會讓人以為已經有保護
function announceReady() {
  const steps = ["準備好了，開始偵測。"];
  // 威脅模型 R02：設定被 settings.json 改過時要讓使用者知道，不能悄悄生效
  if (SETTINGS_OVERRIDES.length) steps.push(`注意，這次用的是自訂設定，改了 ${SETTINGS_OVERRIDES.length} 項。`);
  if (!detector.hybrid) steps.push("AI 判斷沒有載入，這次只用數學判斷，突然出現的人可能來不及提醒。停止後再按開始會重試。");
  if (motionDenied) steps.push("沒有動作感測器的權限，手機拿歪時不會提醒。重新整理網頁後再按開始，可以重新允許。");
  else if (!gravitySeen) steps.push("收不到這支手機的動作感測器，手機拿歪時不會提醒。");      // Android 沒有權限視窗，被關掉時也不會有錯誤
  if (frontCamera) steps.push("目前用的是前鏡頭，請改用有後鏡頭的手機。");
  // 省電模式會拒絕：功能在，但螢幕照樣會關，所以看有沒有真的要到
  if (!wakeLock || wakeLock.released) steps.push(SCREEN_MAY_LOCK);
  // 新的 iPhone 也走這條路，速度不一定慢：只說真正的差別。真的太慢時，警報規則會另外說「偵測變慢」
  // 威脅模型 R05：網址的 ?nogpu 會關掉深度偵測（別人傳的連結或 QR 也可能帶著），要說出原因
  const forcedCpu = new URLSearchParams(location.search).has("nogpu") && !!navigator.gpu;
  if (yolo.backend === "wasm" && !C.DEPTH_ON_WASM) steps.push(forcedCpu ? "網址設定成不用顯示晶片，所以不會提醒頭上的障礙。" : "這支手機不會提醒頭上的障礙。");
  else if (depth && !depthReadyTold) steps.push("頭上障礙的偵測還在載入，行人和車輛已經可以偵測。");
  audio.speakSteps(steps, true);
  $("banner").focus();
}
$("startBtn").onclick = async () => {
  if (starting) return;
  // 辨識引擎初始化失敗後，同一個網頁裡不能再試：重新載入才有機會，事先說清楚，免得以為按了沒反應
  if (engineBroken) {
    audio.say("重新載入網頁，等一下請再按一次開始", 3, true);
    $("startError").textContent = "重新載入網頁，等一下請再按一次開始。";
    $("startBtn").disabled = true;
    setTimeout(() => location.reload(), 3500);
    return;
  }
  starting = true;
  window.blindnavStarted = true;      // 開始偵測後不要再自動重新整理（見 index.html）
  const id = ++runId;
  $("startError").textContent = "";
  $("startBtn").disabled = true;
  try {
    // 這三件事都要在點擊當下同步呼叫，iPhone 才允許語音、聲音與動作感測器
    let firstTime = true;
    try { firstTime = !localStorage.getItem("blindnav-started"); } catch (e) { /* 無痕模式 */ }
    // 權限視窗沒有聲音提示，事先說清楚會發生什麼
    audio.say(firstTime ? "正在啟動。手機會詢問相機權限，請按允許。" : "正在啟動，請稍候", 1);
    if (navigator.vibrate) navigator.vibrate(60);
    // 第一次下載可能要好幾分鐘：螢幕自動關掉的話下載會中斷，要從按下開始就保持常亮
    requestWakeLock();
    const gyroReady = enableGyro();
    const audioReady = audio.unlock();
    await audioReady;
    await gyroReady;
    await inFlight.catch(() => {});     // 上一輪還在跑的辨識要等它結束，模型不能同時跑兩次
    if (!navigator.mediaDevices) throw new Error("insecure");
    stream = await navigator.mediaDevices.getUserMedia(CAMERA_OPTIONS);
    video.srcObject = stream;
    // 省電模式等情況下 play() 可能一直不回應：等一下就繼續，鏡頭監看會處理真的沒畫面的情況
    await Promise.race([video.play().catch(e => { if (e.name !== "AbortError") throw e; }), new Promise(ok => setTimeout(ok, 5000))]);
    $("stage").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    if (video.videoHeight) $("stage").style.setProperty("--ar", video.videoWidth / video.videoHeight);
    frontCamera = stream.getVideoTracks()[0]?.getSettings?.().facingMode === "user";
    if (isIOS && !overlayRaf) overlayRaf = requestAnimationFrame(renderOverlay);
    try { localStorage.setItem("blindnav-started", "1"); } catch (e) { /* 無痕模式 */ }
    everAlive = false; resumePending = false; cameraBlocked = false;
    lostSince = null; toldLost = false; lostVoiceGap = 30000;
    lastResultAt = lastStartVoice = lastVideoChange = performance.now();
    $("intro").hidden = true;
    $("app").inert = false;
    $("stopBtn").focus();
    // 手機記憶體不夠時，系統會直接關掉分頁，程式完全沒有機會處理；重新開啟後只會發現上次沒做完。
    // 這時改用省記憶體的方式（CPU、小模型、不跑深度），不要讓使用者一直卡在同一個地方。
    let lowMemory = false;
    try {
      lowMemory = navigator.deviceMemory > 0 && navigator.deviceMemory <= C.LOW_MEMORY_GB
        || Date.now() - Number(localStorage.getItem("blindnav-low-memory") || 0) < LOW_MEMORY_DAYS * 86400000;
      if (localStorage.getItem("blindnav-loading") === "1") {
        lowMemory = true;
        localStorage.setItem("blindnav-low-memory", String(Date.now()));
        audio.say("上次載入時網頁被關掉了，這次改用比較省記憶體的方式", 1, true);
      }
      localStorage.setItem("blindnav-loading", "1");
    } catch (e) { /* 無痕模式 */ }
    if (lowMemory) C.USE_WEBGPU = false;
    try {
      await loadModels(id);
    } catch (e) {
      console.error(e);
      engineBroken = !yolo && !e.isDownload;
      const failed = new Error(e.message || String(e));
      failed.name = "ModelLoadError";
      throw failed;
    }
    if (id !== runId) return;           // 載入模型時已經按了停止
    // 只有 WASM 的手機每秒僅約 4 幀（報告實驗四），運算要留給碰撞偵測
    if (C.DEPTH_ENABLED && !depth && (yolo.backend !== "wasm" || C.DEPTH_ON_WASM)) { depth = new DepthWorker(); depth.start(); }
    await loadHybrid();
    if (id !== runId) return;
    if (!detector) detector = new HazardDetector(yolo, depth);
    if (!detector.hybrid) detector.useHybrid(hybridSpec);
    detector.reset();
    engine = new AlertEngine();
    lastTracks = []; lastHazards = []; hasFrame = false;
    running = true;
    beepLogged = false; frameErrors = 0;
    if (prefs.fieldlog) fieldlog.start({ text: `${MODES[prefs.mode]} ${yolo.backend} ${navigator.userAgent.slice(0, 80)}` });
    audio.start();
    requestWakeLock();
    setConn("wait", "載入中…");
    setBanner("idle", "載入中…");
    lastResultAt = lastStartVoice = lastVideoChange = performance.now();
    // 深度模型第一次運算會佔住顯示晶片好幾秒，辨識也會跟著停：開始走之前先做完，最多等一下，網路慢時不能讓人一直等
    const waitMs = C.DEPTH_WARMUP_WAIT_SEC * 1000, waitUntil = performance.now() + waitMs;
    setLoading("快好了", 85, 99);
    while (depth && !depth.ready && !depth.error && performance.now() < waitUntil && id === runId) {
      // 模型好了或時間到都會往下走，所以看兩者較快的：以前只看下載量，時間到就停在六十幾直接消失（使用者回報）
      setLoading("快好了", 85 + 14 * Math.max(depth.progress / 2, 1 - (waitUntil - performance.now()) / waitMs));
      await new Promise(ok => setTimeout(ok, 200));
    }
    if (id !== runId) return;
    depthReadyTold = !depth || depth.ready || !!depth.error;
    lastResultAt = lastVideoChange = performance.now();
    loop(id);
  } catch (e) {
    console.error(e);
    if (id !== runId) return;      // 這次啟動早就被停掉了：晚來的失敗不能關掉後來重新開始的那一次
    const message = startErrorText(e);
    try { localStorage.removeItem("blindnav-loading"); } catch (e2) { /* 無痕模式 */ }
    stopAll();
    starting = false;
    $("startBtn").disabled = false;
    // 畫面多顯示技術細節（語音不念）：回報問題時看得到真正的原因
    $("startError").textContent = message + `（${e.name}: ${String(e.message || e).slice(0, 160)}）`;
    audio.say(message, 3, true);
  } finally {
    if (id === runId) {
      starting = false;
      $("startBtn").disabled = false;
    }
  }
};

// 實測紀錄：這句警報屬於哪一種、針對哪個物體（碰撞時間最短的；沒有的話取最近的）
function alertKind(text, pri) {
  if (pri === C.SPEECH_PRIORITY.scene) return text === C.CROSSWALK_TEXT ? "斑馬線" : "紅綠燈";
  const hazard = Object.entries(C.STATIC_ALERT_TEXT).find(([, t]) => text.endsWith(t.replace("{dir}，", "")));
  if (hazard) return C.STATIC_TEXT[hazard[0]];
  return { 4: "停", 3: "危險", 2.5: "注意", 2: "很近", 1: "很快／橫越" }[pri] ?? "其他";
}
// text：念的那句；空的＝只有嗶聲
function alertTarget(tracks, text = "") {
  // 障礙物的警報要記障礙物，不能記成旁邊最近的行人
  if (lastHazards.length && Object.values(C.STATIC_TEXT).includes(alertKind(text, 0))) return lastHazards[0];
  const seen = tracks.filter(tr => !tr.isPredicted);
  const hits = seen.filter(tr => tr.inCollisionZone && Number.isFinite(tr.ttcSec));
  if (hits.length) return hits.reduce((a, b) => (b.ttcSec < a.ttcSec ? b : a));
  if (lastHazards.length && !text) return lastHazards[0];
  const near = seen.filter(tr => Number.isFinite(tr.distanceM));
  return near.length ? near.reduce((a, b) => (b.distanceM < a.distanceM ? b : a)) : null;
}

// 沒有在看的時候（停止、鏡頭中斷、辨識卡住），舊的框和公尺數不能留在畫面上
function clearPicture() {
  overlayState = null; cancelAnimationFrame(overlayRaf); overlayRaf = 0;
  octx.clearRect(0, 0, octx.canvas.width, octx.canvas.height);
  lastTracks = []; lastHazards = []; hasFrame = false;
  updatePanel(frameSummary([]), { bannerOn: {} }, []);
}

function stopAll() {
  if (running) { fieldlog.stop(); savePrefs(); }      // savePrefs：首頁的紀錄摘要要跟著更新
  running = false;
  setLoading(null);
  try { localStorage.removeItem("blindnav-loading"); } catch (e) { /* 無痕模式 */ }
  runId++;
  clearTimeout(loopTimer);
  audio.stop();
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
  clearPicture(); setBanner("idle", "準備中");   // 上一次的紅色警報不能留到下次開始
  wakeLock?.release().catch(() => {});     // 停止後螢幕可以正常關閉，省電
  wakeLock = null;
  videoFrozen = audio.paused = false;
  everAlive = false; resumePending = false; cameraBlocked = false; lostSince = null; toldLost = false;
  $("app").inert = true;     // 開始畫面蓋住主畫面時，螢幕閱讀器不能摸到後面的按鈕
  setConn("wait", "已停止");
  $("intro").hidden = false;
}
function playVoiceGuide() {
  $("startError").textContent = "";
  if (!window.speechSynthesis || !window.SpeechSynthesisUtterance) {
    $("startError").textContent = "此瀏覽器不支援語音播報，請改用支援語音的瀏覽器。";
    $("notice").textContent = "此瀏覽器不支援語音播報。";
    return;
  }
  $("notice").textContent = "";
  audio.unlock();              // 說明裡要示範提示音，開始偵測之前也要有聲音
  audio.setEnabled(true);
  $("voiceBtn").textContent = "🔊 聲音 開";
  $("voiceBtn").setAttribute("aria-pressed", "true");
  audio.hush();
  audio.speakSteps(GUIDE_STEPS);    // 優先順序最低：任何警報都可以打斷
}
$("helpBtn").onclick = playVoiceGuide;
$("helpNowBtn").onclick = playVoiceGuide;
// 停止要按兩次：走路時誤觸不會讓保護突然消失
$("stopBtn").onclick = () => {
  const now = performance.now();
  if (now - stopArmed > 3000) {
    stopArmed = now;
    $("stopBtn").textContent = "再按一次停止";
    clearTimeout(stopTimer);
    stopTimer = setTimeout(() => { $("stopBtn").textContent = "■ 停止"; }, 3000);
    audio.say("再按一次停止偵測", 3, true);
    return;
  }
  stopArmed = 0;
  clearTimeout(stopTimer);
  $("stopBtn").textContent = "■ 停止";
  stopAll();
  // 下載模型中也可以停止，開始鍵要馬上能再按（下載會在背景繼續）
  starting = false;
  $("startBtn").disabled = false;
  $("startBtn").focus();
  audio.say("偵測已停止。", 1, true);
  if (navigator.vibrate) navigator.vibrate([60, 80, 60]);
};
// 按了就是想聽，聲音關閉時也念；優先順序低，真的有危險時會被打斷。點影像或警報文字都可以，不用找按鈕
// （12-06 依使用者要求拿掉下方藍色的「目前狀況」按鈕；警報文字可用讀螢幕點兩下或鍵盤 Enter／空白鍵觸發）
$("banner").onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("banner").click(); } };
$("stage").onclick = $("banner").onclick = () => {
  // 按了就是現在想聽：打斷操作說明，不要排在長句後面；正在念警報時排在警報後面
  if (audio.speakingPri <= 0) { audio.stopSteps(); audio.hush(); }
  if (navigator.vibrate) navigator.vibrate(30);
  const state = protectionState();
  const scene = hasFrame ? (cameraBlocked ? C.CAMERA_BLOCKED_TEXT + "。" : "") + sceneSummary(lastTracks, lastHazards)
    + (depth && !depth.ready && !depth.error ? "頭上障礙還沒開始偵測。" : "") : "";
  audio.say(LOST_TEXT[state] || (state === "starting" ? "正在啟動，請稍候" : (scene || "正在分析，請稍候")), 0, true);
};
$("rateBtn").onclick = () => {
  prefs.rate = (prefs.rate + 1) % RATES.length;
  savePrefs();
  audio.stopSteps(); audio.hush();
  audio.say("語速" + RATES[prefs.rate][0], 1, true);
};
$("logBtn").onclick = () => {
  prefs.fieldlog = !prefs.fieldlog;
  savePrefs();
  audio.stopSteps(); audio.hush();
  audio.say("實測紀錄" + (prefs.fieldlog ? "開啟" : "關閉"), 1, true);
};
// 匯出成 CSV 給報告用；紀錄只在這支手機裡，不會自動送到任何地方
// 手機上用系統分享面板（iPhone 可直接存到雲端硬碟）；不能分享的瀏覽器照舊下載
$("exportBtn").onclick = async () => {
  const sum = fieldlog.summary();
  if (!fieldlog.events.length) { audio.say("還沒有實測紀錄", 1, true); return; }
  const name = `heard-it-come-實測紀錄-${new Date().toLocaleDateString("sv")}.csv`;      // sv：年-月-日；toISOString 是格林威治時間，早上 8 點前會寫成前一天
  const file = new File([fieldlog.csv()], name, { type: "text/csv" });
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: name });
      audio.say(`已匯出 ${sum.alerts} 句警報的紀錄`, 1, true);
      return;
    } catch (e) {
      if (e.name === "AbortError") return;   // 使用者自己取消
    }
  }
  const url = URL.createObjectURL(file);
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
  audio.say(`已匯出 ${sum.alerts} 句警報的紀錄`, 1, true);
};
$("falseBtn").onclick = () => { audio.say(fieldlog.mark("false"), 1, true); savePrefs(); };
$("missBtn").onclick = () => { audio.say(fieldlog.mark("miss"), 1, true); savePrefs(); };
$("modeBtn").onclick = () => {
  prefs.mode = prefs.mode === "voice" ? "beep" : "voice";
  savePrefs();
  audio.stopSteps(); audio.hush();
  audio.say("提示方式：" + MODES[prefs.mode], 1, true);
};
// 看不到電量的人，手機沒電就是保護突然消失：電量低時提早說（不支援的瀏覽器略過）
navigator.getBattery?.().then(b => {
  const told = new Set();
  const check = () => {
    if (!running || b.charging) return;
    const level = [0.05, 0.1, 0.2].find(v => b.level <= v);      // 只看目前所在的那一級，剩 4% 才開始用也只念一次
    if (!level || told.has(level)) return;
    told.add(level);
    const left = Math.round(b.level * 100);
    audio.sayUntilHeard(left <= 5 ? `手機電量剩百分之 ${left}，偵測可能很快就會停止` : `手機電量剩百分之 ${left}`, 1, true);
  };
  b.addEventListener("levelchange", check);
  setInterval(check, 60000);
}).catch(() => {});
// 使用者自己離開或重新整理不算當掉（當掉時不會有這個事件）
window.addEventListener("pagehide", () => { try { localStorage.removeItem("blindnav-loading"); } catch (e) { /* 無痕模式 */ } });
// 瀏覽器不能語音，或手機沒有中文語音（會聽不到或亂念）：改讓螢幕閱讀器念狀態列，也要說清楚怎麼解決
function checkChineseVoice() {
  const voices = window.speechSynthesis?.getVoices() || [];
  if (window.speechSynthesis && !voices.length) return;      // 語音清單還沒載入，等 voiceschanged
  if (voices.some(v => /^(zh|cmn|yue)/i.test(v.lang))) return;
  $("banner").setAttribute("aria-live", "assertive");
  const text = window.speechSynthesis
    ? "這支手機沒有中文語音，請到手機設定的文字轉語音安裝中文語音。警示音與震動仍然有效。"
    : "這個瀏覽器不支援語音播報，請改用 Chrome 或 Safari。警示音與震動仍然有效。";
  if (!$("startError").textContent) $("startError").textContent = text;
}
checkChineseVoice();
window.speechSynthesis?.addEventListener?.("voiceschanged", checkChineseVoice);
$("app").inert = true;
$("voiceBtn").onclick = () => {
  audio.setEnabled(!audio.enabled);
  $("voiceBtn").textContent = audio.enabled ? "🔊 聲音 開" : "🔇 聲音 關";
  $("voiceBtn").setAttribute("aria-pressed", String(audio.enabled));
  // 要說實話：iPhone 網頁不能震動
  audio.say(audio.enabled ? "聲音開啟"
    : (navigator.vibrate ? "聲音關閉，警報改用震動，只有「停」會念出來" : "聲音關閉，這支手機不能震動，只有「停」會念出來"), 1, true);
};

// ---------- 開啟網頁時：讀取 settings.json ----------
// 用電腦開啟時（有滑鼠的螢幕才顯示這一塊）畫出這個網址的 QR code，讓協助者用手機一掃就開。
// localhost 不畫：手機掃了會連到手機自己；這時請掃 serve.py 黑色視窗裡的 QR code。
function showQr() {
  const box = $("qrBox");
  if (!matchMedia("(hover:hover) and (pointer:fine)").matches) return;
  if (/^(localhost|127\.|\[::1\]$)/.test(location.hostname) || location.protocol !== "https:") return;
  try {
    const svg = qrSvg(location.origin + location.pathname);   // 不帶 ?nogpu 等參數：掃的人拿到的是完整功能（威脅模型 R05）
    if (!svg) return;              // 網址太長：只顯示文字
    box.prepend(svg);
    box.classList.add("has-code");
  } catch (e) {
    console.warn("QR code 產生失敗", e);
  }
}

(async () => {
  const warnings = await loadSettings();
  warnings.forEach(w => console.warn(w));
  RATES[1][1] = C.SPEECH_RATE;
  savePrefs();
  if (warnings.length) $("startError").textContent = warnings.join("\n");
  setupTicks();
  if (!window.isSecureContext) {
    $("startError").textContent = "這個網址不是 https，手機瀏覽器不會允許使用鏡頭。請改用 https 網址開啟（見 README）。";
  }
  $("pageUrl").textContent = location.href;
  showQr();
  // 沒有 WebGPU 的手機不跑深度模型：開始畫面不能說會提醒頭上的障礙
  if (!navigator.gpu) $("featureOverhead").hidden = true;
})();
