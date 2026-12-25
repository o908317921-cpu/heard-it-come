// 相機自體運動補償（對應 blindnav/motion.py）：估計「鏡頭轉動造成的整幅畫面位移」，從物體速度中扣掉。
//
// TTC 是相對使用者的碰撞時間，往前走不影響它；但鏡頭左右轉動會讓整個畫面一起橫移，
// 靜止的行人看起來就像在橫向移動。兩種估計方法：
//   - 陀螺儀：手機回傳角速度 ω，畫面位移速度 = f × ω（f 為焦距像素）。
//   - 背景位移比對：Python 版用 OpenCV 光流；瀏覽器沒有 OpenCV，改用「投影比對」——
//     把背景每一欄、每一列的平均亮度排成兩條曲線，找前後兩幀最吻合的位移。
//     往前走時畫面是對稱放大，曲線中心不會移動，所以只量到鏡頭轉動。
import { C } from "./config.js";
import { focalPx } from "./analysis.js";

// 鏡頭俯仰角（度，正 = 朝上、0 = 水平）：zRatio 是重力加速度在螢幕法線（z 軸）的分量 ÷ 總長。
// 後鏡頭朝 −z；Android 平放螢幕朝上時 z ≈ +1（鏡頭朝地 −90°），iPhone 回報的 z 正負號相反。
// 離線分析用它求地平線位置（地平線在畫面中線上方 f·tan(俯仰) 像素），才能由腳的位置估距離與來人身高。
// 手機往左右歪了幾度（0＝畫面是正的）。x、y 是重力在手機兩軸的分量，screenAngle 是螢幕轉了幾度；只看大小，不分哪一邊
export function cameraRollDeg(x, y, screenAngle = 0) {
  const [side, up] = screenAngle % 180 ? [y, x] : [x, y];
  return Math.atan2(Math.abs(side), Math.abs(up)) * 180 / Math.PI;
}
export function cameraPitchDeg(zRatio, ios) {
  const z = Math.max(-1, Math.min(1, zRatio));
  return Math.asin(ios ? z : -z) * 180 / Math.PI;
}

// 灰階圖縮小（區域平均）：gray 為 Float32Array 或 Uint8Array，回傳 Float32Array
export function downsample(gray, w, h, outW, outH) {
  const out = new Float32Array(outW * outH);
  const kx = w / outW, ky = h / outH;
  for (let oy = 0; oy < outH; oy++) {
    const y0 = Math.floor(oy * ky), y1 = Math.max(y0 + 1, Math.floor((oy + 1) * ky));
    for (let ox = 0; ox < outW; ox++) {
      const x0 = Math.floor(ox * kx), x1 = Math.max(x0 + 1, Math.floor((ox + 1) * kx));
      let sum = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) sum += gray[y * w + x];
      out[oy * outW + ox] = sum / ((y1 - y0) * (x1 - x0));
    }
  }
  return out;
}

// 背景（mask=1）每一欄或每一列的平均亮度；背景像素太少的位置記為 NaN
function profile(img, mask, w, h, alongX) {
  const n = alongX ? w : h, m = alongX ? h : w;
  const out = new Float32Array(n);
  for (let a = 0; a < n; a++) {
    let sum = 0, count = 0;
    for (let b = 0; b < m; b++) {
      const i = alongX ? b * w + a : a * w + b;
      if (mask[i]) { sum += img[i]; count++; }
    }
    out[a] = count >= m * 0.3 ? sum / count : NaN;
  }
  // 減掉平均值，亮度整體變化（例如自動曝光）不影響比對
  let mean = 0, valid = 0;
  for (const v of out) if (!Number.isNaN(v)) { mean += v; valid++; }
  mean /= Math.max(valid, 1);
  for (let i = 0; i < n; i++) out[i] -= mean;
  return out;
}

// 找 cur[x] ≈ prev[x - s] 的最佳 s（畫面內容往右／下移為正）；不可信時回傳 null
function bestShift(prev, cur, maxShift) {
  const n = cur.length, errors = [];
  for (let s = -maxShift; s <= maxShift; s++) {
    let sum = 0, count = 0;
    for (let x = Math.max(0, s); x < Math.min(n, n + s); x++) {
      const a = cur[x], b = prev[x - s];
      if (Number.isNaN(a) || Number.isNaN(b)) continue;
      sum += Math.abs(a - b);
      count++;
    }
    errors.push(count >= n * 0.5 ? sum / count : Infinity);
  }
  let k = 0;
  for (let i = 1; i < errors.length; i++) if (errors[i] < errors[k]) k = i;
  const finite = errors.filter(Number.isFinite);
  if (!Number.isFinite(errors[k]) || k === 0 || k === errors.length - 1) return null;
  const mean = finite.reduce((a, b) => a + b, 0) / finite.length;
  if (mean < 1e-6 || mean / Math.max(errors[k], 1e-6) < C.FLOW_MIN_CONTRAST) return null;
  // 拋物線內插，取得小數點以下的位移
  const [e0, e1, e2] = [errors[k - 1], errors[k], errors[k + 1]];
  const denom = e0 - 2 * e1 + e2;
  const frac = Number.isFinite(denom) && Math.abs(denom) > 1e-9 ? 0.5 * (e0 - e2) / denom : 0;
  return k - maxShift + Math.max(-0.5, Math.min(0.5, frac));
}

// 使用者是不是停下來了：走路時身體每一步都會上下震，加速度的大小會跟著變；拿著手機站著幾乎不變。
// 用大小（不分方向），所以和手機怎麼拿無關；轉動手機也會被當成在走，這時警示照舊，不會因此變安靜
export class StepSensor {
  constructor() { this.samples = []; this.known = null; }   // known：上一次判斷 [時間, 在不在走]
  add(a, now) {                                 // a：含重力的加速度（m/s²）；now：毫秒
    const n = Math.hypot(a.x, a.y, a.z);
    if (!Number.isFinite(n)) return;
    this.samples.push([now, n]);
    while (now - this.samples[0][0] > 1000) this.samples.shift();
  }
  // true 在走、false 停著、null 不知道（沒有感測器、資料太少或已經過時）
  walking(now) {
    const v = this.samples;
    // 手機忙的時候資料會短暫變少：1 秒內沿用上一次的判斷，警示音才不會在輕響和急促之間跳
    if (v.length < 8 || now - v[v.length - 1][0] > 500 || v[v.length - 1][0] - v[0][0] < 700) return this.known && now - this.known[0] <= 1000 ? this.known[1] : null;
    const m = v.reduce((s, q) => s + q[1], 0) / v.length;
    const moving = Math.sqrt(v.reduce((s, q) => s + (q[1] - m) ** 2, 0) / v.length) >= C.WALK_SHAKE_MS2;
    this.known = [now, moving];
    return moving;
  }
}

// 自動量焦距：只用左右轉（走路時身體本來就會左右擺；上下晃混著往前走造成的位移，比較不準）。
// estimate() 回傳「長邊 640 畫面」的焦距（像素），樣本不夠或太散時 null
// 用整段的迴歸斜率，不用逐幀相除：畫面比陀螺儀晚幾十毫秒而且忽長忽短，逐幀的比值會亂跳，斜率則互相抵消
export class FocalEstimator {
  constructor() { this.samples = []; this.lastYaw = null; }
  // flowVx：背景比對的畫面位移（像素／秒）；yaw：陀螺儀（弧度／秒）；longSide：畫面長邊（像素）
  add(flowVx, yaw, longSide) {
    if (!Number.isFinite(flowVx) || !Number.isFinite(yaw)) return;
    if (this.lastYaw != null) this.samples.push([yaw, flowVx * 640 / longSide, this.lastYaw]);
    this.lastYaw = yaw;
    if (this.samples.length > 400) this.samples.shift();
  }
  static fit(v) {
    const n = v.length, mx = v.reduce((a, q) => a + q[0], 0) / n, my = v.reduce((a, q) => a + q[1], 0) / n;
    let xx = 0, xy = 0, yy = 0;
    for (const [x, y] of v) { xx += (x - mx) ** 2; xy += (x - mx) * (y - my); yy += (y - my) ** 2; }
    return { f: xy / xx, base: my - xy / xx * mx, yaw: Math.sqrt(xx / n), corr: xy / Math.sqrt(xx * yy) };
  }
  estimate() {
    if (this.samples.length < C.FOCAL_MIN_SAMPLES) return null;
    // 影像比陀螺儀晚零點幾幀（每支手機不同）：把陀螺儀往前移 0～1 幀，取和畫面最吻合的
    const all = [0, 0.25, 0.5, 0.75, 1].map(k => this.samples.map(([a, y, b]) => [a + (b - a) * k, y]))
      .reduce((best, v) => (FocalEstimator.fit(v).corr > FocalEstimator.fit(best).corr ? v : best));
    const first = FocalEstimator.fit(all), off = all.map(([x, y]) => Math.abs(y - first.base - first.f * x));
    const limit = 3 * 1.4826 * [...off].sort((a, b) => a - b)[off.length >> 1] + 1;       // 背景比對偶爾認錯的離譜樣本不算
    const kept = all.filter((_, i) => off[i] <= limit);
    if (kept.length < C.FOCAL_MIN_SAMPLES) return null;
    const { f, yaw, corr } = FocalEstimator.fit(kept);
    return yaw >= C.FOCAL_MIN_YAW && corr >= C.FOCAL_MIN_CORR && f > 300 && f < 1200 ? f : null;
  }
}

export class CameraMotionEstimator {
  constructor(mode = null) {
    this.mode = mode || C.CAMERA_MOTION_MODE;
    this.focal = new FocalEstimator();      // 鏡頭不會變：重新開始偵測（reset）時保留
    this.reset();
  }

  reset() {
    this.prevSmall = null;
    this.prevSize = null;
    this.prevTs = null;
    this.offsetX = 0;
    this.offsetY = 0;
    this.heading = [];    // [時間, 累積位移 x]，用來算近幾秒的平均朝向
  }

  flow(small, sw, sh, dt, excludeBoxes, k) {
    const mask = new Uint8Array(sw * sh).fill(1);
    for (const [x1, y1, x2, y2] of excludeBoxes) {
      const bx0 = Math.max(0, Math.floor(x1 / k)), bx1 = Math.min(sw, Math.ceil(x2 / k) + 1);
      const by0 = Math.max(0, Math.floor(y1 / k)), by1 = Math.min(sh, Math.ceil(y2 / k) + 1);
      for (let y = by0; y < by1; y++) mask.fill(0, y * sw + bx0, y * sw + bx1);
    }
    let background = 0;
    for (const v of mask) background += v;
    if (background < sw * sh * C.FLOW_MIN_BACKGROUND) return null;  // 物體擋住大半畫面
    const sx = bestShift(profile(this.prevSmall, mask, sw, sh, true), profile(small, mask, sw, sh, true),
      C.FLOW_MAX_SHIFT);
    if (sx == null) return null;
    const sy = bestShift(profile(this.prevSmall, mask, sw, sh, false), profile(small, mask, sw, sh, false),
      C.FLOW_MAX_SHIFT);
    return [sx * k / dt, (sy ?? 0) * k / dt];
  }

  // gray：灰階畫面；gyro：[偏航, 俯仰] 角速度（rad/s，正值代表背景往右／往下移）或 null
  update(gray, w, h, ts, { excludeBoxes = [], gyro = null, pathRatio = C.COLLISION_ZONE_RATIO } = {}) {
    const k = w / C.FLOW_WIDTH;
    const sw = C.FLOW_WIDTH, sh = Math.max(1, Math.round(h / k));
    const small = downsample(gray, w, h, sw, sh);
    const dt = this.prevTs == null ? null : ts - this.prevTs;

    let gyroV = null;
    if (gyro && (this.mode === "auto" || this.mode === "gyro")) {
      const f = focalPx(w, h) * C.GYRO_GAIN;
      gyroV = [f * gyro[0], f * gyro[1]];
    }
    let flowV = null;
    if ((this.mode === "auto" || this.mode === "flow") && this.prevSmall && dt > 0 && dt <= 1
        && this.prevSize === `${sw}x${sh}`) {
      flowV = this.flow(small, sw, sh, dt, excludeBoxes, k);
    }

    if (gyro && flowV) this.focal.add(flowV[0], gyro[0], Math.max(w, h));

    let vx = 0, vy = 0, source = "none";
    if (gyroV && flowV && Math.abs(gyroV[0] - flowV[0]) <= C.MOTION_AGREE_PX_S
        && Math.abs(gyroV[1] - flowV[1]) <= C.MOTION_AGREE_PX_S) {
      [vx, vy, source] = [(gyroV[0] + flowV[0]) / 2, (gyroV[1] + flowV[1]) / 2, "gyro+flow"];
    } else if (gyroV) {
      [vx, vy, source] = [gyroV[0], gyroV[1], "gyro"];
    } else if (flowV) {
      [vx, vy, source] = [flowV[0], flowV[1], "flow"];
    }
    if (Math.abs(vx) < C.FLOW_DEADBAND_PX_S) vx = 0;
    if (Math.abs(vy) < C.FLOW_DEADBAND_PX_S) vy = 0;

    if (dt > 0 && dt <= 1) {
      this.offsetX += vx * dt;
      this.offsetY += vy * dt;
    }
    this.prevSmall = small;
    this.prevSize = `${sw}x${sh}`;
    this.prevTs = ts;

    // 行走路徑自適應：中心 = 畫面中央 +（目前累積位移 − 近幾秒平均）
    let center = w / 2;
    if (C.PATH_ADAPTIVE) {
      this.heading.push([ts, this.offsetX]);
      while (this.heading.length && ts - this.heading[0][0] > C.PATH_ADAPT_SEC) this.heading.shift();
      const meanOffset = this.heading.reduce((s, [, x]) => s + x, 0) / this.heading.length;
      const half = w * pathRatio / 2;
      center = Math.min(w - half, Math.max(half, w / 2 + this.offsetX - meanOffset));
    }
    return { vx, vy, offsetX: this.offsetX, offsetY: this.offsetY, source, pathCenterX: center };
  }
}
