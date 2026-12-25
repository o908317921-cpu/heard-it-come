// 模擬實驗：沒有實拍影片時，用「已知真實碰撞時間」的合成場景，跑真正的 HazardDetector，
// 比較各種辨識流程組合的「及時警告率、誤報率、最差提前時間」。
// 畫面是針孔相機投影出來的框（加上框抖動、漏抓、偶爾框錯、胸前手機走路的上下晃與左右擺＋對應的陀螺儀讀數）。
// 框的雜訊照實拍量的（tests/video.html 跑完會印出來；行人、每秒 10 幀取樣）。11-29 先用 6 段室外影片，12-03 加上 16 段室內地板格子影片
// 一起算（依樣本數加權，共約 1400 個樣本）：側邊與上緣 σ ≈ 0.5 px + 1.47% 框高（室內多人遮擋、手臂擺動，比室外大）、
// 下緣（腳，走路時前後擺）≈ 0.5 px + 2.4% 框高、追蹤中途漏抓約 1%、框錯（框高突然差 10% 以上）約 0.3%。
// 原本是猜的（每條邊 1.5 px + 2%、漏抓 5%、框錯 2%），比實拍大約 2 倍。手機晃動（pitchDeg、yawDeg、stepHz）還是猜的：影片沒有陀螺儀資料
import { C } from "../js/config.js";
import { focalPx } from "../js/analysis.js";
import { alertLevelOf } from "../js/alerts.js";
import { HazardDetector } from "../js/detector.js";

// 手機直放在胸前：畫面是直的 480×640（App 要 640×480，直拿時手機給直的；實拍影片也是直的）。11-29 以前誤用橫的 640×480，
// 左右看得到的範圍變成半邊 37°（直拿只有約 29°），「佔畫面高度幾成」的門檻代表的距離也不同。
// 鏡頭就是設定裡的焦距（已用實拍校正）。每次 runOnce 重讀，回歸測試才能換回舊的鏡頭和畫面
// headOutShoulder：人的中心（頭）跑出畫面左右邊時，框的上緣是肩膀不是頭頂（實拍 IMG_4571 的灰帽T，11-29 加入）
export const FRAME = { w: 480, h: 640, headOutShoulder: true, hybrid: null, camH: null, pitch: 0, yaw: 0, lens: 1, size: 1, measured: 0, drift: 0, depth: false, across: false };   // drift：框誤差的記憶時間（秒），0＝每幀獨立；真實影片約 0.3（相鄰 33 毫秒相關約 0.9）
//   // depth：車子有長度（v3.7）；false＝以前的「紙板車」
let wander = null;          // 每條邊目前的誤差與時間
//   // measured：手機量到的焦距 ÷ 真實焦距（0＝不使用，等於 AUTO_FOCAL 關）
//   // lens：真實焦距 ÷ 系統以為的；size：真實尺寸 ÷ 常見尺寸
//   // yaw：手機朝向偏離前進方向幾度（正＝畫面內容往右移）
//   // camH、pitch：手機實際高度（m）與俯仰角（度，正＝朝上），盲點掃描用
   // hybrid：models/hybrid-model.json 的內容；null＝純數學
let W = FRAME.w, H = FRAME.h, F = focalPx(W, H);
export const NOISE = { edgePx: 0.5, edgeRatio: 0.0147, footRatio: 0.024, dropout: 0.01, glitch: 0.005, pitchDeg: 2.5, yawDeg: 3, stepHz: 1.8 };
// 「加倍雜訊」（壓力測試）：實測值全部乘 2（陰天、晚上、手抖得比較厲害時）。報告的壓力數據和回歸測試都用這一組，只在這裡改
export const STRESS_NOISE = { edgePx: 1, edgeRatio: 0.0294, footRatio: 0.048, dropout: 0.02, glitch: 0.01, pitchDeg: 5 };

const LENGTH_M = { bike: 1.7, scooter: 1.8, car: 4.5, bus: 11, truck: 6 };   // 車長（公尺），FRAME.depth 才用
export const across = s => FRAME.depth && FRAME.across && !!LENGTH_M[s.kind] && Math.hypot(s.vx, s.vz) <= 0.3;
// 物體：類別、真實高、寬（公尺）。小孩用 person 類別但只有 1.1 m 高（偵測器以為是 1.7 m）
const KINDS = {
  walker: ["person", 1.7, 0.5], child: ["person", 1.1, 0.35],
  bike: ["bicycle", 1.0, 0.6], scooter: ["motorcycle", 1.1, 0.7], car: ["car", 1.5, 1.8], bus: ["bus", 3.2, 2.5], truck: ["truck", 3.0, 2.5],
};
// x0/z0：起點（相對使用者，公尺）；vx/vz：物體自己的速度；u：使用者往前走的速度
export const SCENARIOS = [
  { name: "正面走來（我在走）", kind: "walker", x0: 0, z0: 14, vx: 0, vz: -1.3, u: 1.0 },
  { name: "正面走來（我站著）", kind: "walker", x0: 0.1, z0: 10, vx: 0, vz: -1.4, u: 0 },
  { name: "斜向切入、會撞上", kind: "walker", x0: -4, z0: 10, vx: 4 / 6, vz: -10 / 6 + 1.0, u: 1.0 },
  { name: "腳踏車正面騎來", kind: "bike", x0: 0.2, z0: 25, vx: 0, vz: -4, u: 1.0 },
  { name: "遠處高速機車", kind: "scooter", x0: 0, z0: 35, vx: 0, vz: -6, u: 0 },
  { name: "小孩正面走來", kind: "child", x0: 0, z0: 10, vx: 0, vz: -1.0, u: 1.0 },
  { name: "路上站著的人", kind: "walker", x0: 0.1, z0: 9, vx: 0, vz: 0, u: 1.2 },
  { name: "錯身而過 0.9 m", kind: "walker", x0: 0.9, z0: 14, vx: 0, vz: -1.3, u: 1.0 },
  { name: "錯身而過 1.5 m", kind: "walker", x0: 1.5, z0: 14, vx: 0, vz: -1.3, u: 1.0 },
  { name: "遠處橫越", kind: "walker", x0: -4, z0: 8, vx: 1.4, vz: 0, u: 0 },
  { name: "前方 2 m 先橫越過去", kind: "walker", x0: -3, z0: 4.5, vx: 1.4, vz: 0, u: 1.0 },
  { name: "往前走遠", kind: "walker", x0: 0, z0: 4, vx: 0, vz: 1.5, u: 1.0 },
  { name: "路邊站著的人 1.3 m", kind: "walker", x0: 1.3, z0: 10, vx: 0, vz: 0, u: 1.2 },
];

// 驗證用（議會二）：調整時沒看過的場景，避免只對上面 13 個過度擬合
export const HELD_OUT = [
  // 手機直拿時水平半視角約 24°（焦距 545 px、寬 480 px），再斜的來人鏡頭根本看不到，是物理極限，所以用 20°
  { name: "右邊 20° 斜向切入、會撞上", kind: "walker", x0: 2.9, z0: 8, vx: -2.9 / 5, vz: -8 / 5 + 1.0, u: 1.0 },
  { name: "錯身而過 0.5 m（該喊）", kind: "walker", x0: 0.5, z0: 14, vx: 0, vz: -1.3, u: 1.0 },
  { name: "錯身而過 1.2 m", kind: "walker", x0: 1.2, z0: 14, vx: 0, vz: -1.3, u: 1.0 },
  { name: "小孩錯身而過 0.9 m", kind: "child", x0: 0.9, z0: 10, vx: 0, vz: -1.0, u: 1.0 },
  { name: "5 m 處突然出現、正面走來", kind: "walker", x0: 0.1, z0: 5, vx: 0, vz: -1.3, u: 1.0 },
];

// 額外檢查（不列入上面兩組的統計）：走過來之後停在使用者前面
export const EXTRA = [
  { name: "走過來停在 2.5 m（我站著）", kind: "walker", x0: 0.1, z0: 10, vx: 0, vz: -1.4, u: 0, stopZ: 2.5 },
  { name: "走過來停在 1.5 m（我站著）", kind: "walker", x0: 0.1, z0: 9, vx: 0, vz: -1.4, u: 0, stopZ: 1.5 },
  // 實拍 IMG_4571 的灰帽T：從右前方很近處斜切進畫面，頭比身體晚進來、腳又在畫面下緣外，最後從面前 1.3 m 經過（不會撞上）
  { name: "右前方很近處斜切進畫面（頭晚進來）", kind: "walker", x0: 1.6, z0: 1.8, vx: -1.0, vz: -0.3, u: 0 },
];
// 跟隨（12/15 使用者實測回報：跟在別人後面走會一直響）。前三個應該安靜，後兩個前面的人突然停下、必須警示
export const FOLLOWING = [
  { name: "跟在 1 m 後面走", kind: "walker", x0: 0.1, z0: 1.0, vx: 0, vz: 0, u: 1.2, follow: { ampM: 0.15, periodSec: 5 }, sec: 30 },
  { name: "跟在 1.5 m 後面走", kind: "walker", x0: 0.1, z0: 1.5, vx: 0, vz: 0, u: 1.2, follow: { ampM: 0.2, periodSec: 5 }, sec: 30 },
  { name: "跟在 2.5 m 後面走", kind: "walker", x0: 0.1, z0: 2.5, vx: 0, vz: 0, u: 1.2, follow: { ampM: 0.3, periodSec: 6 }, sec: 30 },
  { name: "跟在 1.5 m，前面的人突然停下", kind: "walker", x0: 0.1, z0: 1.5, vx: 0, vz: 0, u: 1.2, follow: { ampM: 0.2, periodSec: 5, leaderStopsAt: 8 } },
  { name: "跟在 2.5 m，前面的人突然停下", kind: "walker", x0: 0.1, z0: 2.5, vx: 0, vz: 0, u: 1.2, follow: { ampM: 0.3, periodSec: 6, leaderStopsAt: 8 } },
];
// 車輛（12/17 加入：IMG_4573 走過路邊停車時誤報）。truth() 只看中心，車寬 1.8 m，x0 是車子中心的橫向距離
export const VEHICLES = [
  { name: "走過路邊停車 2 m", kind: "car", x0: 2.0, z0: 14, vx: 0, vz: 0, u: 1.2 },
  { name: "走過路邊停車 2.5 m", kind: "car", x0: -2.5, z0: 14, vx: 0, vz: 0, u: 1.2 },
  { name: "走過路邊停的機車 1.2 m", kind: "scooter", x0: 1.2, z0: 10, vx: 0, vz: 0, u: 1.2 },
  { name: "對向來車從旁邊過 2.5 m", kind: "car", x0: -2.5, z0: 35, vx: 0, vz: -6, u: 1.2 },
  { name: "車正面開過來", kind: "car", x0: 0.2, z0: 25, vx: 0, vz: -4, u: 1.0 },
  { name: "車斜向開過來、會撞上", kind: "car", x0: -5, z0: 15, vx: 5 / 4.5, vz: -15 / 4.5 + 1.0, u: 1.0 },
  // v3.6：中心不在正前方、但車身會撞到人。以前只看中心，偏 1 m 的車完全不響
  { name: "車偏右 0.8 m 開過來（車身會撞到）", kind: "car", x0: 0.8, z0: 28, vx: 0, vz: -4, u: 1.1 },
  { name: "車偏左 1 m 開過來（車身會撞到）", kind: "car", x0: -1.0, z0: 28, vx: 0, vz: -4, u: 1.1 },
  { name: "停著的車偏 0.8 m（車身會撞到）", kind: "car", x0: 0.8, z0: 14, vx: 0, vz: 0, u: 1.2 },
  // v3.6 開發中曾把「接近速度 > 4 m/s」當成算錯：小孩矮、速度被高估，跑過來時就不響了
  { name: "小孩正面跑過來", kind: "child", x0: 0.1, z0: 20, vx: 0, vz: -2.8, u: 1.4 },
  { name: "小孩斜向跑過來、會撞上", kind: "child", x0: -4, z0: 14, vx: 1.14, vz: -2.5, u: 1.4 },
  // v3.6：比鏡頭矮的人腳一超出畫面，以前就算不出他在靠近；使用者走得慢時會漏
  { name: "慢慢走向站著的小孩 0.7 m/s", kind: "child", x0: 0.1, z0: 5, vx: 0, vz: 0, u: 0.7 },
  { name: "公車正面開過來", kind: "bus", x0: 0.3, z0: 30, vx: 0, vz: -4, u: 1.1 },
  { name: "公車偏左 1.3 m 開過來（車身會撞到）", kind: "bus", x0: -1.3, z0: 30, vx: 0, vz: -4, u: 1.1 },
  { name: "停著的卡車偏 0.9 m（車身會撞到）", kind: "truck", x0: 0.9, z0: 14, vx: 0, vz: 0, u: 1.1 },
  { name: "走過路邊停的公車 2.3 m", kind: "bus", x0: 2.3, z0: 14, vx: 0, vz: 0, u: 1.1 },
  { name: "機車斜向騎過來、會撞上", kind: "scooter", x0: 5, z0: 15, vx: -5 / 4, vz: -15 / 4 + 1.0, u: 1.0 },
];
// 前方距離；有 stopZ 的物體走到那裡就停下（使用者站著不動時）
function zAt(s, t) {
  // 跟在別人後面走：距離在 z0 附近忽遠忽近（兩人步伐不同）；leaderStopsAt 之後前面的人停下，我照 u 繼續走近
  if (s.follow) {
    const sway = u => s.follow.ampM * Math.sin(2 * Math.PI * u / s.follow.periodSec);
    const stop = s.follow.leaderStopsAt ?? Infinity;
    return t < stop ? s.z0 + sway(t) : s.z0 + sway(stop) - s.u * (t - stop);
  }
  const z = s.z0 + (s.vz - s.u) * t;
  return s.stopZ != null ? Math.max(s.stopZ, z) : z;
}

// 會不會撞上、何時撞上：相對位置 Z ≤ 0.6 m 時橫向 |X| ≤ 0.6 m（兩人各半個身寬再加一點）；車身比較寬，半個車寬加半個人寬以內就會撞到（v3.6）
export function truth(s) {
  for (let t = 0; t < 20; t += 0.01) {
    const [x, z] = s.path ? s.path(t) : [s.x0 + s.vx * t, zAt(s, t)];   // path：中途會改變動作的路線
    if (z <= 0.6) return Math.abs(x) <= Math.max(0.6, (across(s) ? LENGTH_M[s.kind] : KINDS[s.kind][2]) * FRAME.size / 2 + 0.25) ? t : null;
  }
  return null;
}

function rng(seed) {   // mulberry32
  return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const gauss = r => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());

// 胸前手機：走路時上下晃（步頻）與左右擺（半步頻）；站著只有很小的手抖。回傳畫面平移量（像素）
function cameraShift(t, walking) {
  const a = walking ? 1 : 0.15, rad = Math.PI / 180, w = 2 * Math.PI * NOISE.stepHz;
  return [F * NOISE.yawDeg * rad * a * Math.sin(w / 2 * t), F * NOISE.pitchDeg * rad * a * Math.sin(w * t)];
}

// 第 t 秒畫面上的框（沒看到回傳 null）
function boxAt(s, t, r) {
  const label = KINDS[s.kind][0], hm = KINDS[s.kind][1] * FRAME.size, wm = KINDS[s.kind][2] * FRAME.size, camH = FRAME.camH ?? C.CAMERA_HEIGHT_CM / 100, mid = H / 2 + F * Math.tan(FRAME.pitch * Math.PI / 180);
  const [x, z] = s.path ? s.path(t) : [s.x0 + s.vx * t, zAt(s, t)];   // path：中途會改變動作的路線
  if (z < 0.3) return null;
  const [dx, dy] = cameraShift(t, s.u > 0);
  const cx = W / 2 + F * (FRAME.yaw ? Math.tan(Math.atan2(x, z) + FRAME.yaw * Math.PI / 180) : x / z) + dx, half = F * wm / 2 / z;
  let box = [cx - half, mid - F * (hm - camH) / z + dy, cx + half, mid + F * camH / z + dy];
  // 車有長度：畫面上靠中線的那一邊常是車子較遠的那一端。(x, z) 是離我較近那一面的中心，車身照行駛方向往後延伸；停著的車預設和路平行，FRAME.across＝停著的車都橫著停
  if (FRAME.depth && LENGTH_M[s.kind]) {
    const v = Math.hypot(s.vx, s.vz), sgn = s.vz > 0 ? 1 : -1, a = v > 0.3 ? Math.atan2(sgn * s.vx, sgn * s.vz) : 0;     // 車身方向，取往前方延伸的那一頭
    const len = LENGTH_M[s.kind] * FRAME.size, ex = across(s) ? 0 : len * Math.sin(a), ez = across(s) ? wm : len * Math.cos(a), hw = (across(s) ? len : wm) / 2;
    for (const e of [-hw, hw]) { const px = x + ex + e, pz = z + Math.max(ez, 0.1), u = W / 2 + F * (FRAME.yaw ? Math.tan(Math.atan2(px, pz) + FRAME.yaw * Math.PI / 180) : px / pz) + dx; box[0] = Math.min(box[0], u); box[2] = Math.max(box[2], u); }
    if (across(s)) { box[0] = Math.min(box[0], cx - F * hw / z); box[2] = Math.max(box[2], cx + F * hw / z); }
  }
  // 頭在身體寬度的正中間：中心在畫面外時頭也在外面，看得到的最高點是肩膀（頭頂往下約 18% 身高）
  if (FRAME.headOutShoulder && label === "person" && (cx < 0 || cx > W)) box[1] += F * 0.18 * hm / z;
  const h = box[3] - box[1], sigma = NOISE.edgePx + NOISE.edgeRatio * h, foot = NOISE.edgePx + NOISE.footRatio * h;
  const e = box.map(() => gauss(r));
  if (FRAME.drift) { const k = wander ? Math.exp((wander.t - t) / FRAME.drift) : 0; e.forEach((v, i) => { e[i] = k * (wander?.e[i] ?? 0) + Math.sqrt(1 - k * k) * v; }); wander = { t, e: [...e] }; }
  box = box.map((v, i) => v + (i === 3 ? foot : sigma) * e[i]);
  if (r() < NOISE.glitch) box[3] += 0.3 * (box[3] - box[1]);   // 偶爾框錯（框到兩個人、多框到影子）
  box = [Math.max(0, box[0]), Math.max(0, box[1]), Math.min(W - 1, box[2]), Math.min(H - 1, box[3])].map(Math.round);
  if (box[2] - box[0] < 4 || box[3] - box[1] < 8) return null;
  return { box, score: 0.9, rawLabel: label };
}

class SimYolo {
  constructor() { this.next = []; this.backend = "sim"; }
  async detect() { return this.next; }
  buildMask(det) {
    const [x1, y1, x2, y2] = det.box;
    return { data: new Uint8Array(1).fill(1), gw: 1, gh: 1, x: x1, y: y1, cell: 1, area: (x2 - x1) * (y2 - y1) * 0.6 };
  }
}
const frame = (() => {
  const data = new Uint8ClampedArray(W * H * 4);
  for (let i = 0; i < W * H; i++) { const v = (i * 7919) % 255; data[i * 4] = data[i * 4 + 1] = data[i * 4 + 2] = v; data[i * 4 + 3] = 255; }
  return { canvas: null, imageData: { data }, width: W, height: H };   // 直的、橫的像素數一樣，換方向只改寬高
})();

const RANK = { SAFE: 0, NOTICE: 1, DANGER: 2, STOP: 3 };
// 跑一個場景一次：回傳第一次「注意／危險／停」的時間與 TTC 誤差
export async function runOnce(s, fps, seed, onFrame = null) {   // onFrame(t, tracks, 真實框)：除錯用
  [W, H] = [FRAME.w, FRAME.h];
  const assumed = C.CAMERA_FOCAL_LENGTH_PX;
  wander = null;
  [frame.width, frame.height, F] = [W, H, focalPx(W, H) * FRAME.lens];
  if (FRAME.measured) C.CAMERA_FOCAL_LENGTH_PX = assumed * FRAME.lens * FRAME.measured;      // 晃動補償、距離門檻也用量到的焦距
  const r = rng(seed), yolo = new SimYolo(), det = new HazardDetector(yolo, null);
  if (FRAME.hybrid) det.useHybrid(FRAME.hybrid);
  if (FRAME.hybrid && FRAME.measured) det.hybrid.setFocal(FRAME.hybrid.const.FOCAL_640 * FRAME.lens * FRAME.measured);
  if (FRAME.pitch) det.pitchDeg = FRAME.pitch;
  const tc = truth(s), end = (tc ?? s.sec ?? 12) + 0.3, first = { NOTICE: null, DANGER: null, STOP: null }, ttcErr = [];
  const t0 = r() / fps;   // 起始相位錯開
  for (let k = 0; ; k++) {
    const t = t0 + k / fps;
    if (t > end) break;
    const b = r() < NOISE.dropout ? null : boxAt(s, t, r);
    yolo.next = b ? [b] : [];
    // 陀螺儀：跟 App 一樣是「這一幀期間的平均角速度」（app.js 把 devicemotion 讀數累加後取平均），
    // 所以等於兩幀之間畫面平移量 ÷ 時間 ÷ 焦距（rad/s），加一點雜訊
    const [ax, ay] = cameraShift(t - 1 / fps, s.u > 0), [bx, by] = cameraShift(t, s.u > 0);
    const gyro = [(bx - ax) * fps / F + 0.01 * gauss(r), (by - ay) * fps / F + 0.01 * gauss(r)];
    const tracks = await det.process(frame, t, gyro);
    onFrame?.(t, tracks, b);
    let level = 0;
    for (const tr of tracks) {
      level = Math.max(level, RANK[alertLevelOf(tr)]);
      if (tc != null && tr.inCollisionZone && Number.isFinite(tr.ttcSec) && tc - t >= 1 && tc - t <= 4) ttcErr.push(Math.abs(tr.ttcSec - (tc - t)));
    }
    for (const [name, rank] of Object.entries(RANK)) if (rank && level >= rank && first[name] == null) first[name] = t;
  }
  C.CAMERA_FOCAL_LENGTH_PX = assumed;
  return { tc, first, ttcErr };
}

const quantile = (xs, q) => { if (!xs.length) return NaN; const v = [...xs].sort((a, b) => a - b); return v[Math.min(v.length - 1, Math.floor(q * v.length))]; };

// 一組設定跑完所有場景 × 幀率 × 亂數種子，回傳彙總指標
export async function evaluate(settings, { fpsList = [4, 10], seeds = [1, 2, 3], scenarios = SCENARIOS } = {}) {
  const saved = Object.fromEntries(Object.keys(settings).map(k => [k, C[k]]));
  Object.assign(C, settings);
  const leads = [], err = [], perScenario = {};
  let hits = 0, timely = 0, misses = 0, safe = 0, falseAlarms = 0, noticeFa = 0;
  try {
    for (const s of scenarios) for (const fps of fpsList) for (const seed of seeds) {
      const { tc, first, ttcErr } = await runOnce(s, fps, seed * 1000 + fps);
      err.push(...ttcErr);
      const row = perScenario[s.name] ??= { runs: 0, ok: 0 };
      row.runs++;
      if (tc != null) {
        hits++;
        const warnAt = first.DANGER;   // 危險或停
        const lead = warnAt == null ? 0 : Math.max(0, tc - warnAt);
        leads.push(lead);
        if (warnAt == null) misses++;
        if (lead >= C.TTC_URGENT_SEC - 0.3) { timely++; row.ok++; }   // 至少約 1.5 秒前喊危險
      } else {
        safe++;
        if (first.DANGER != null) falseAlarms++; else row.ok++;
        if (first.NOTICE != null) noticeFa++;
      }
    }
  } finally { Object.assign(C, saved); }
  return {
    timelyRate: timely / hits, missRate: misses / hits, falseAlarmRate: falseAlarms / safe, noticeRate: noticeFa / safe,
    worstLead: Math.min(...leads), p5Lead: quantile(leads, 0.05), medianLead: quantile(leads, 0.5),
    ttcMedianErr: quantile(err, 0.5), perScenario,
  };
}

// 要比較的四個因子（每個都是設定開關，預設值＝現在的 App）
export const FACTORS = [
  ["TTC 估計", [["原本（15 px/s 門檻）", { TTC_FLOOR_NORMALIZED: false }], ["相對門檻", { TTC_FLOOR_NORMALIZED: true }], ["信賴下界", { TTC_LOWER_BOUND: true }]]],
  ["腳底向量", [["完整", {}], ["只否決錯身", { GROUND_VETO_ONLY: true }], ["關閉", { GROUND_VECTOR_ENABLED: false }]]],
  ["預測落點", [["有", {}], ["沒有", { ABLATE_LANDING: true }]]],
  ["確認等待", [["有", {}], ["沒有", { ZONE_CONFIRM_OFF: true }]]],
];
export function combinations() {
  let out = [[[], {}]];
  for (const [, levels] of FACTORS) {
    out = out.flatMap(([names, set]) => levels.map(([n, s]) => [[...names, n], { ...set, ...s }]));
  }
  return out;
}

// 消融（一次拿掉一個）：完整版當基準，每列只關掉一個模組，看少了它變差多少。
// 每個模組都已經有自己的開關；這裡只是把「關掉它」的設定列在一起（tests/ablation.mjs 會跑這張表）
export const ABLATIONS = [
  ["完整（目前預設）", {}],
  ["TTC 改回固定 15 px/s 門檻", { TTC_FLOOR_NORMALIZED: false }],
  ["拿掉 x/h 落點（改回畫面像素外推）", { LANDING_SCALE_INVARIANT: false }],
  ["拿掉側邊切框推回中心", { SI_SIDE_CUT_CORRECT: false }],
  ["拿掉 x/h 否決腳底向量", { SI_VETOES_GROUND: false }],
  ["拿掉走出畫面判斷", { SI_EXIT_VETO: false }],
  ["拿掉斜率收縮", { SI_SLOPE_SHRINK_Z: 0 }],
  ["拿掉暫留遇矛盾解除", { TTC_HOLD_RELEASE_ON_CONTRADICTION: false }],
  ["拿掉新軌跡只算實測證據", { ZONE_HITS_MEASURED_ONLY: false }],
  ["拿掉追蹤用累積位移扣手機轉動", { TRACK_GMC_OFFSET: false }],
  ["拿掉腳底向量", { GROUND_VECTOR_ENABLED: false }],
  ["拿掉確認等待", { ZONE_CONFIRM_OFF: true }],
  ["拿掉全域運動補償", { ABLATE_GMC: true }],
  ["ByteTrack 換成貪婪配對", { ABLATE_TRACKER: true }],
  ["拿掉預測落點（只要靠近就算）", { ABLATE_LANDING: true }],
  ["拿掉頭進畫面前的樣本修剪", { LOOMING_ENTRY_TRIM: false }],
  ["拿掉腳出畫面倒數保留較短 TTC", { GROUND_HOLD_KEEPS_SHORTER: false }],
  ["拿掉只切側邊時照算框高", { SIDE_CUT_LOOMING: false }],
  ["拿掉側邊切到時保留撞上判定", { SI_HOLD_WHEN_SIDE_CUT: false }],
  ["拿掉側邊走出畫面不暫留", { EXIT_SIDE_NO_HOLD: false }],
  ["拿掉不暫留時保留歷史", { EXIT_HOLD_KEEPS_HISTORY: false }],
  ["門檻不跟焦距換算（沿用焦距 700 時調的像素門檻）", { THRESHOLDS_FOLLOW_FOCAL: false }],
];
