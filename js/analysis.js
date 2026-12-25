// 核心演算法：分級、TTC、碰撞預測、多線索距離、深度圖靜態障礙等純計算（對應 blindnav/analysis.py）。
import { C } from "./config.js";

export function computeIou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

export function median(values) {
  const n = values.length;
  if (!n) return NaN;
  const sorted = Float64Array.from(values).sort();
  return n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
}

// 依「面積變化率」(%/秒) 分級：慢/中/快。已在較高等級時要降到門檻 × SPEED_HYSTERESIS 以下才降級。
export function classifyGrowth(growthPctS, prevLevel = null) {
  let walkMax = C.GROWTH_WALK_MAX_PCT_S, runMin = C.GROWTH_RUN_MIN_PCT_S;
  if (prevLevel === "fast") runMin *= C.SPEED_HYSTERESIS;
  if (prevLevel === "medium" || prevLevel === "fast") walkMax *= C.SPEED_HYSTERESIS;
  if (growthPctS < walkMax) return "slow";
  if (growthPctS < runMin) return "medium";
  return "fast";
}

// 依 [x, y] 轉折點做分段線性內插；超出最後一點時固定為最後一點的 y。
export function piecewiseLinear(value, points) {
  if (value <= points[0][0]) return points[0][1];
  for (let i = 0; i < points.length - 1; i++) {
    const [x0, y0] = points[i], [x1, y1] = points[i + 1];
    if (value <= x1) return y0 + (y1 - y0) * (value - x0) / Math.max(x1 - x0, 1e-9);
  }
  return points[points.length - 1][1];
}

// 0 → 0%、橙色門檻 → 35%、紅色門檻 → 60%、滿格值 → 100%
export function levelToRiskPct(value, orangeAt, redAt, fullAt) {
  return piecewiseLinear(value, [[0, 0], [orangeAt, C.PROBABILITY_ORANGE_PCT],
    [redAt, C.PROBABILITY_RED_PCT], [fullAt, 100]]);
}

// 回傳 [橙色門檻, 紅色門檻, 滿格值]；scale 依物體種類放大（汽車、公車比人大）
export function proximityThresholds(scale = 1.0) {
  return [C.PROXIMITY_ORANGE_RATIO, C.PROXIMITY_RED_RATIO, C.PROXIMITY_FULL_RATIO]
    .map(v => Math.min(C.PROXIMITY_MAX_RATIO, v * scale));
}

// 橫向速度（每秒移動幾個物體高度）。只計算「已在行走路徑上」或「正朝路徑移動」的物體。
export function lateralRate(relativeVx, footX, frameWidth, heightPx, pathRatio = C.COLLISION_ZONE_RATIO,
                            centerX = null) {
  const offset = footX - (centerX == null ? frameWidth / 2 : centerX);
  const inPath = Math.abs(offset) <= frameWidth * pathRatio / 2;
  const movingTowardPath = offset * relativeVx < 0;
  if (!(inPath || movingTowardPath)) return 0;
  return Math.abs(relativeVx) / Math.max(heightPx, 1);
}

// 橫向速度換算到與「面積變化率」相同的刻度，兩種速度才能放在同一條速度條上比較
export function lateralToSpeedPct(rate) {
  return piecewiseLinear(rate, [
    [0, 0],
    [C.LATERAL_MEDIUM_RATE, C.GROWTH_WALK_MAX_PCT_S],
    [C.LATERAL_FAST_RATE, C.GROWTH_RUN_MIN_PCT_S],
    [C.LATERAL_FAST_RATE * 2.5, C.GROWTH_GAUGE_MAX_PCT_S],
  ]);
}

// 只給畫面顯示用（風險百分比、進度條）；要不要警報、念什麼一律看 alerts.js 的 alertLevelOf
// 碰撞風險 = TTC 預測、距離、速度三者取最大值；並保證橙色 ≥ 35%、紅色 ≥ 60%
// 軌跡不會進入行走路徑（onCourse=false）時，距離與速度只算一部分，也不保底
export function combinedRiskPct(ttcProbability, occupancyRatio, proximityLevel, speedPctS, speedLevel,
                                proximityScale = 1.0, onCourse = true) {
  let proximityRisk = levelToRiskPct(occupancyRatio, ...proximityThresholds(proximityScale));
  let speedRisk = levelToRiskPct(speedPctS, C.GROWTH_WALK_MAX_PCT_S, C.GROWTH_RUN_MIN_PCT_S,
    C.GROWTH_GAUGE_MAX_PCT_S);
  const floors = { ORANGE: C.PROBABILITY_ORANGE_PCT, RED: C.PROBABILITY_RED_PCT,
                   medium: C.PROBABILITY_ORANGE_PCT, fast: C.PROBABILITY_RED_PCT };
  let levelFloor = Math.max(floors[proximityLevel] || 0, floors[speedLevel] || 0);
  if (C.TRAJECTORY_FIRST && !onCourse) {
    proximityRisk *= C.OFF_COURSE_RISK_SCALE;
    speedRisk *= C.OFF_COURSE_RISK_SCALE;
    levelFloor = 0;
  }
  const risk = Math.min(100, Math.max(ttcProbability, proximityRisk, speedRisk, levelFloor));
  return Math.round(risk * 10) / 10;
}

export function riskColor(probability) {
  if (probability >= C.PROBABILITY_RED_PCT) return C.LEVEL_COLORS.RED;
  if (probability >= C.PROBABILITY_ORANGE_PCT) return C.LEVEL_COLORS.ORANGE;
  return C.LEVEL_COLORS.GREEN;
}

// 依物體佔畫面比例分級：GREEN（遠）/ ORANGE（偏近）/ RED（過近），同樣帶遲滯
export function classifyProximity(occupancyRatio, prevLevel = null, scale = 1.0) {
  let [orangeOn, redOn] = proximityThresholds(scale);
  if (prevLevel === "RED") redOn *= C.PROXIMITY_HYSTERESIS;
  if (prevLevel === "ORANGE" || prevLevel === "RED") orangeOn *= C.PROXIMITY_HYSTERESIS;
  if (occupancyRatio >= redOn) return "RED";
  if (occupancyRatio >= orangeOn) return "ORANGE";
  return "GREEN";
}


// 對一組 (時間, 數值) 做線性回歸，回傳斜率；比前後兩幀相減更抗雜訊
export function linearSlope(times, values) {
  const n = times.length;
  if (n < 2) return 0;
  const t0 = times[0];
  let mt = 0, mv = 0;
  for (let i = 0; i < n; i++) { mt += times[i] - t0; mv += values[i]; }
  mt /= n; mv /= n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const dt = times[i] - t0 - mt;
    num += dt * (values[i] - mv);
    den += dt * dt;
  }
  return den < 1e-12 ? 0 : num / den;
}

// TTC 達到上限值代表「預測不到會碰撞」，不應顯示成數字
export function ttcIsMeaningful(ttcSec) {
  return Number.isFinite(ttcSec) && ttcSec < C.TTC_MAX_CLAMP_SEC;
}

// 「迫近」(looming) 碰撞時間公式 TTC = h / (dh/dt)；dh/dt 太小視為不會碰撞
export function computeTtc(height, dhDt) {
  // 信賴下界模式：dh/dt 已經是保守估計，雜訊大時自然接近 0，不需要另外的門檻
  if (C.TTC_LOWER_BOUND) return dhDt > 0 ? Math.max(0, Math.min(height / dhDt, C.TTC_MAX_CLAMP_SEC)) : Infinity;
  if (C.TTC_FLOOR_NORMALIZED ? dhDt < C.TTC_FLOOR_ABS_MIN * focalScale() || dhDt < C.TTC_FLOOR_REL * height
    : dhDt < C.MIN_DH_DT_FOR_TTC * focalScale()) return Infinity;
  return Math.max(0, Math.min(height / dhDt, C.TTC_MAX_CLAMP_SEC));
}

export function estimatePersonDistanceCm(pixelHeight) {
  if (pixelHeight <= 1) return Infinity;
  const cameraDistance = C.CAMERA_FOCAL_LENGTH_PX * C.PERSON_REAL_HEIGHT_CM / pixelHeight;
  return Math.sqrt(Math.max(0, cameraDistance ** 2 - C.CAMERA_HEIGHT_CM ** 2));
}

export function classifyApproach(distanceSpeedCmS) {
  if (distanceSpeedCmS > C.APPROACH_SPEED_THRESHOLD_CM_S) return "approaching";
  if (distanceSpeedCmS < -C.APPROACH_SPEED_THRESHOLD_CM_S) return "receding";
  return "stable";
}

// 時間窗回歸：取「近 windowSec 秒」與整段歷史較短者，但至少 minFrames 幀。
// history 的每一項是 [時間, ...]
export function regressionWindow(history, now, windowSec = C.TRAJECTORY_WINDOW_SEC,
                                 minFrames = C.TRAJECTORY_MIN_FRAMES) {
  const recent = history.filter(item => now - item[0] <= windowSec);
  return recent.length < minFrames ? history.slice(-minFrames) : recent;
}

export function relativeVelocity(vx, vy) {
  return [vx - C.CAMERA_VELOCITY_X_PX_S, vy - C.CAMERA_VELOCITY_Y_PX_S];
}

// 預測物體是否會進入使用者行走路徑：TTC = h / (dh/dt)，再用速度外推 TTC 秒後的位置。
// 回傳 [ttc, [預測 x, 預測 y], 是否命中]
export function predictCollision({ footX, footY, objectWidth, frameWidth, frameHeight, vx, vy,
                                   height, dhDt, pathRatio, centerX = null }) {
  const ttc = computeTtc(height, dhDt);
  if (!Number.isFinite(ttc)) return [Infinity, [footX, footY], false];
  const [rvx, rvy] = relativeVelocity(vx, vy);
  const cx = centerX == null ? frameWidth / 2 : centerX;
  const predictedOffset = footX - cx + rvx * ttc;
  const predictedX = cx + predictedOffset;
  const predictedY = footY + rvy * ttc;
  const pathHalf = frameWidth * pathRatio / 2;
  const objectHalf = Math.max(1, objectWidth / 2);
  const insideX = Math.abs(predictedOffset) <= pathHalf + objectHalf;
  // 只排除「往畫面上方退去」的物體。正面走來的物體落地點本來就會超出畫面下緣，
  // 不能當成不會撞上（報告公式 3-6 也只看水平落點）。
  const insideY = predictedY >= -objectWidth;
  return [ttc, [predictedX, predictedY], insideX && insideY];
}

// 影像尺度的相對成長率 (ds/dt)/s，也就是 1/TTC（每秒）。
// 尺度 s = fH/Z 對時間是曲線：直接對 s 做直線回歸，斜率代表的是時間窗中段的成長，
// 時間窗 1 秒時 TTC 3 秒會被算成約 4 秒。等速趨近時 1/s = Z/(fH) 對時間是嚴格的直線，
// 所以改對 1/s 回歸：TTC = (1/s) ÷ (−斜率)，沒有這個偏差。
// 用 Theil–Sen（所有兩兩斜率的中位數）而不是最小平方：人多時框常常有一兩幀跳掉
// （兩個人被框成一個、被前面的人擋住只框到一半），最小平方會被那一幀拉出很大的「靠近速度」，中位數不會。
// z > 0：改回傳 τ⁻¹ 的單邊信賴下界。Sen (1968) 斜率信賴區間：成對斜率排序後取第 (N + z·√(n(n−1)(2n+5)/18)) / 2 個；
// 1/h 的斜率靠近時是負的，取偏大（較不負）的那一側就是「最不危險」的估計
export function loomingRate(times, sizes, z = 0) {
  const inverse = sizes.map(s => 1 / Math.max(s, 1)), n = times.length, slopes = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) if (times[j] > times[i]) slopes.push((inverse[j] - inverse[i]) / (times[j] - times[i]));
  }
  if (!slopes.length) return 0;
  let slope = median(slopes);
  if (z > 0) {
    slopes.sort((a, b) => a - b);
    const half = z * Math.sqrt(n * (n - 1) * (2 * n + 5) / 18);
    slope = slopes[Math.min(slopes.length - 1, Math.ceil((slopes.length + half) / 2) - 1)];
  }
  const last = times[n - 1];
  const fittedNow = median(inverse.map((v, i) => v + slope * (last - times[i])));
  return fittedNow > 0 ? -slope / fittedNow : 0;
}

// 估計框高成長率（可代入 TTC = h / (dh/dt)）。win 的每一項是 [時間, x, y, 高, 寬, 頭頂離地平線, 側邊被切到]。
// 物體上下被畫面切掉時框高不再隨距離等比例變大，TTC 會高估（報告實驗一 0.5 m/s 的誤差來源），
// 這時優先看物體上半部（頭頂到地平線的距離，同樣與距離成反比）的成長率；看不到頭頂才用框寬。
// 框寬在腳被切掉的過程中不可靠：張開的雙腿跑出畫面，框反而變窄，「停」會晚將近 1 秒。
// 腳被切掉又很矮（鏡頭上仰時最下緣露出的一顆頭）量不出靠近速度，不算。
// 框都沒被切到時也要對照框寬：真的靠近時高和寬一起變大，只有高變大多半是從遮擋後露出來。
export function loomingDhDt(win, height, sides, reachesPath = false, frameHeight = 0) {
  if (frameHeight && sides.has("bottom") && !sides.has("top") && height < C.TRUNCATED_NEAR_MIN_HEIGHT * focalScale() * frameHeight) return 0;
  const left = sides.has("left"), right = sides.has("right");
  if (!sides.has("top") && !sides.has("bottom")) {
    // 剛從畫面側邊進來、還沒到路徑：看得到的部分越來越多，框高不代表真的在靠近
    // SIDE_CUT_LOOMING：只切側邊時框高本身是完整的；會撞上的斜向來人方位角不變，正是一路貼著畫面邊長大。
    // 不可靠的只有頭還在畫面外的樣本（p[10]），丟掉那些、用其餘的照算
    if (left !== right && !reachesPath) {
      if (!C.SIDE_CUT_LOOMING) return 0;
      win = win.filter(p => !p[10]);
      if (win.length < C.TRAJECTORY_MIN_FRAMES) return 0;
    }
    if (!left && !right) {
      win = win.filter(p => !p[6]);   // 剛才進場時的殘缺框也不能算
      if (win.length < C.TRAJECTORY_MIN_FRAMES) return 0;
    }
  }
  // 頭還在畫面外時記下的樣本（p[10]：側邊被切、看得到的寬度不到全身一半）：框上緣是肩膀，
  // 頭一進來「頭頂到地平線」就跳一大段，被當成快速靠近（實拍 IMG_4571：一幀 TTC 0.45 秒、直接喊停）
  if (C.LOOMING_ENTRY_TRIM) {
    // 只丟「頭進來之前」那段：現在頭還在外面就照舊算（貼著畫面邊撞上來的人，不能因此一直算不出 TTC）
    const k = win.findLastIndex(p => p[10]);
    if (k >= 0 && k < win.length - 1) { win = win.slice(k + 1); if (win.length < C.TRAJECTORY_MIN_FRAMES) return 0; }
  }
  const ts = win.map(p => p[0]), z = C.TTC_LOWER_BOUND ? C.TTC_LB_Z : 0;
  let rate = loomingRate(ts, win.map(p => p[3]), z);
  const widthRate = !left && !right ? loomingRate(ts, win.map(p => p[4]), z) : null;
  if (sides.has("top") || sides.has("bottom")) {
    const tops = win.map(p => p[5]);
    if (!sides.has("top") && Math.min(...tops) >= C.TOP_SCALE_MIN_PX * focalScale()) rate = loomingRate(ts, tops, z);
    else rate = widthRate ?? 0;
  } else if (rate > 0 && widthRate != null && widthRate < rate * C.LOOMING_MIN_WIDTH_SHARE) {
    rate = 0;
  }
  return rate * height;
}

// 與尺度無關的落點（議會二）：x = f·X/Z、h = f·H/Z，所以 x/h = X/H，跟距離 Z 與焦距都無關。
// 對時間窗裡的 x/h 做 Theil–Sen 直線擬合、外推 ttc 秒，乘上這類物體的身高就是撞上那一刻的橫向距離（公尺）。
// 一個時間窗只用一種尺度（換尺度會讓比值跳一下，被當成橫向速度）：上下都沒被切到用框高；腳被切掉但頭看得到用頭頂到地平線；
// 都不行（或被側邊切到）就不判斷，回傳 null。win 的每一項是 [時間, x, y, 高, 寬, 頭頂離地平線, 側邊切, 下緣切, 上緣切]；
// xShift 把存起來的 x 換回現在畫面、以行走方向為 0
export function scaleInvariantLanding(win, xShift, rawLabel, ttc, wasHit = false) {
  const heightCm = C.CLASS_REAL_HEIGHT_CM[rawLabel];
  if (heightCm == null || !Number.isFinite(ttc)) return null;
  // 被側邊切到的框：有推回的中心（第 10 欄）就用它
  const sideOk = p => !p[6] || (C.SI_SIDE_CUT_CORRECT && p[9] != null);
  const cx = p => (p[6] ? p[9] : p[1]);
  const half = p => (p[6] && p[11] != null ? p[11] : p[4] / 2);      // 車身的一半寬（像素）；被側邊切到時是推估的整台寬
  let pts = win.filter(p => sideOk(p) && !p[7] && !p[8]).map(p => [p[0], (cx(p) + xShift) / p[3], half(p) / p[3]]), scaleM = heightCm / 100;
  if (pts.length < C.TRAJECTORY_MIN_FRAMES && heightCm > C.CAMERA_HEIGHT_CM) {
    pts = win.filter(p => sideOk(p) && !p[8] && p[5] >= C.TOP_SCALE_MIN_PX * focalScale()).map(p => [p[0], (cx(p) + xShift) / p[5], half(p) / p[5]]);
    scaleM = (heightCm - C.CAMERA_HEIGHT_CM) / 100;
  }
  if (pts.length < C.TRAJECTORY_MIN_FRAMES) return null;
  const slopes = [];
  for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
    if (pts[j][0] > pts[i][0]) slopes.push((pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0]));
  }
  if (!slopes.length) return null;
  const slope = median(slopes), last = pts[pts.length - 1][0];
  const now = median(pts.map(([t, r]) => r + slope * (last - t)));
  const xAtContactM = (now + shrinkSlope(pts, slope, now, last) * ttc) * scaleM;
  // 落點是車的「中心」：車比人寬，中心在旁邊 0.75 m 的廂型車，車身已經擋在正前方。和腳底向量同一條規則（detector.js 的 halfWidthM）。
  // 只在車身現在就蓋住正前方時才加：車有長度，從路邊停車旁走過時靠中線那一邊會看起來比實際近，一律加的話會一直響（129 號多 4 段）
  const [, x, halfNow] = pts[pts.length - 1];
  const wider = rawLabel === "person" || Math.abs(x) >= halfNow ? 0 : Math.max(0, median(pts.map(p => p[2])) * scaleM - C.HIT_RADIUS_BODY_M);
  const radius = (hitRadiusM(ttc) + wider) * (wasHit ? C.HIT_RELEASE_SCALE : 1);
  return { xAtContactM, hit: Math.abs(xAtContactM) <= radius };
}

// 斜率的標準誤用殘差的 MAD 估（穩健），再把不顯著的斜率往 0 收
export function shrinkSlope(pts, slope, level, last, z = C.SI_SLOPE_SHRINK_Z) {
  if (!(z > 0) || slope === 0) return slope;
  // 3 個點時 MAD 幾乎一定是 0，判斷不了顯不顯著：照原樣用。當成不顯著收成 0 反而更糟
  // （模擬：橫越中的人斜率被收掉，會以為他一直站在正前方，前方 2 m 橫越 48→43、壓力下 46→36）
  if (pts.length < 4) return slope;
  const res = pts.map(([t, x]) => x - (level + slope * (t - last)));
  const mr = median(res), sigma = 1.4826 * median(res.map(r => Math.abs(r - mr)));
  const tm = pts.reduce((s, [t]) => s + t, 0) / pts.length;
  const sxx = pts.reduce((s, [t]) => s + (t - tm) ** 2, 0);
  if (!(sxx > 0)) return 0;
  const se = sigma / Math.sqrt(sxx);
  return slope * Math.max(0, 1 - (z * se) ** 2 / slope ** 2);
}

// 判定「會撞上」的半徑（公尺）：愈久以後的事愈不準，半徑愈小
export function hitRadiusM(ttc) {
  return piecewiseLinear(ttc, [[C.TTC_URGENT_SEC, C.GROUND_HIT_RADIUS_M], [C.TTC_DANGER_SEC, C.HIT_RADIUS_FAR_M]]);
}

// 預測軌跡是否會落在使用者行走路徑上：沿橫向速度外推 min(TTC, horizon) 秒。
// 靜止在路徑上、或途中會穿過路徑的物體都算；從旁邊經過、正往外離開的物體不算。
export function trajectoryOnCourse(footX, objectWidth, frameWidth, relativeVx, ttc,
                                   pathRatio = C.COLLISION_ZONE_RATIO, horizon = C.COURSE_HORIZON_SEC,
                                   centerX = null) {
  const cx = centerX == null ? frameWidth / 2 : centerX;
  const t = Number.isFinite(ttc) ? Math.min(ttc, horizon) : horizon;
  const start = footX - cx, end = start + relativeVx * t;
  const reach = frameWidth * pathRatio / 2 + Math.max(1, objectWidth / 2);
  return start * end <= 0 || Math.abs(end) <= reach;
}

// ============================================================
// 這次量到的速度可不可信；held：目前畫面上留著的舊速度，和新的量測差超過兩倍誤差就是過時了
export function speedTrusted(g) { return !!g && g.speedSe <= Math.max(C.SPEED_MAX_SE_M_S, C.SPEED_MAX_SE_SHARE * Math.hypot(g.vx, g.vz)); }
// closing：快撞上時「距離 ÷ 剩餘秒數」推出的速度。腳出畫面後量不到地面速度，只剩它能說舊速度過時（實例：剩 0.8 秒、1.8 公尺卻還寫 0.1 m/s）
export function speedStale(g, held, closing = 0) {
  if (held == null) return false;
  return (!!g && Math.abs(Math.hypot(g.vx, g.vz) - held) > 2 * g.speedSe) || closing > Math.max(C.SPEED_STALE_RATIO * held, C.SPEED_FAST_M_S / 2);
}

// AI 判定會撞上之後才知道要不要用上面的 closing；這一格有可信的新量測就不動。track 裡留的也清掉，下一格才不會又跑回來
export function dropStaleSpeed(r, track) {
  if (!r.inCollisionZone || r.groundVector?.trusted || !(r.ttcSec > 0) || !speedStale(null, r.speedMs, r.distanceM / r.ttcSec)) return;
  for (const o of [r, track]) if (o) o.speedMs = o.heading = null;
}

// 已經在靠近的物體，過 dt 秒後框高本來就會變大多少（取 ln）：剩 ttc 秒撞上，大小和剩下的時間成反比。
// 「框突然變大」要跟這個比，不然跑到面前的人每一格都像框錯了。沒在靠近就是 0
export function expectedGrowth(ttc, dt, cap = C.SCALE_JUMP_EXPECT_MAX) {
  if (!Number.isFinite(ttc) || dt <= 0) return 0;
  return Math.min(cap, dt >= ttc ? cap : -Math.log(1 - dt / ttc));
}

// 這個人是不是騎在兩輪車上：左右重疊過半、車在人的下半部、人的腳沒有比車輪低。回傳那台車的類別，不是就回傳 null
export function rideOn([x1, y1, x2, y2], bikes) {
  const h = y2 - y1;
  for (const { box: b, rawLabel } of bikes) {
    const overlap = (Math.min(x2, b[2]) - Math.max(x1, b[0])) / Math.max(Math.min(x2 - x1, b[2] - b[0]), 1);
    if (overlap > 0.6 && Math.min(y2, b[3]) - Math.max(y1, b[1]) > 0.15 * h
        && (b[1] + b[3]) / 2 > (y1 + y2) / 2 && y2 <= b[3] + 0.08 * h) return rawLabel;
  }
  return null;
}

// 放大再看時車看得很清楚，要多檢查：車底比人的腳低很多，是停在人前面的車，不是騎著的
export function rideOnZoom(box, bikes) {
  return rideOn(box, bikes.filter(b => b.box[3] <= box[3] + C.RIDER_ZOOM_DROP * (box[3] - box[1])));
}

// 腳底向量：落地點換算到地面，在地面上看對方是不是朝使用者走來
// ============================================================
// 畫面上直線外推看不出斜向走來的人：會撞上的人方位固定，在畫面上的左右位置幾乎不動，
// 外推結果永遠是「從旁邊經過」。落地點換算成地面上的公尺座標後，相對速度向量指向使用者就是會撞上。
//
// 落地點 → 地面座標 [橫向 X, 前方 Z]（公尺，使用者在原點、面向 +Z）。
// xFromHeadingPx：落地點離行走方向中心幾像素；belowHorizonPx：落地點在地平線下幾像素
export function groundPoint(xFromHeadingPx, belowHorizonPx, frameWidth, frameHeight) {
  if (!(belowHorizonPx >= C.GROUND_MIN_BELOW_PX * focalScale())) return null;   // 太接近地平線：差一個像素就是好幾公尺
  const cameraM = C.CAMERA_HEIGHT_CM / 100;
  return [xFromHeadingPx * cameraM / belowHorizonPx, cameraM * focalPx(frameWidth, frameHeight) / belowHorizonPx];
}

// 整個身體都看得到時改用框高當尺：距離 = 焦距 × 實際高度 ÷ 框高，橫向位置再照比例換算。
// 上面的算法要假設手機拿得水平（地平線在畫面正中央），掛在胸前稍微朝下幾度，6 公尺外的人就會差到一倍；
// 用框高就不必知道手機的俯仰。身高跟預設不同只會讓整體等比例縮放，不影響「幾秒後最接近」。
export function groundPointByHeight(xFromHeadingPx, heightPx, rawLabel, frameWidth, frameHeight) {
  const realCm = C.CLASS_REAL_HEIGHT_CM[rawLabel];
  if (realCm == null || !(heightPx > 1)) return null;
  return [xFromHeadingPx * realCm / 100 / heightPx, focalPx(frameWidth, frameHeight) * realCm / 100 / heightPx];
}

// samples：[[時間, X, Z]]。對 X、Z 各做直線回歸得到相對速度向量，算出最接近使用者的時刻與距離。
// now：現在的時間（預設是最後一個樣本）。腳剛出畫面時最後幾個樣本是稍早的，位置要沿速度推到現在，TTC 才不會停住。
// 回傳 {x, z, vx, vz, ttc, missM, missX}；樣本不夠或太舊回傳 null；沒在動或正在遠離時 ttc 為無限大
export function groundApproach(samples, now = null) {
  const n = samples.length;
  if (n < C.GROUND_MIN_SAMPLES || samples[n - 1][0] - samples[0][0] < C.GROUND_MIN_SPAN_SEC) return null;
  const ts = samples.map(s => s[0]);
  const at = now ?? ts[n - 1];
  if (at - ts[n - 1] > C.GROUND_MAX_STALE_SEC) return null;
  const fit = values => {
    const slope = linearSlope(ts, values);
    const mean = v => v.reduce((a, b) => a + b, 0) / v.length;
    return [mean(values) + slope * (at - mean(ts)), slope];   // 用回歸線上「現在」的位置，比單一幀穩定
  };
  const [x, vx] = fit(samples.map(s => s[1])), [z, vz] = fit(samples.map(s => s[2]));
  // 速度的標準誤（公尺／秒）：點離回歸線愈散、時間愈短，這個速度就愈不可信。人剛起步或框在抖時會變大
  const tMean = ts.reduce((a, b) => a + b, 0) / n;
  let rss = 0, stt = 0;
  for (const [t, sx, sz] of samples) {
    rss += (sx - x - vx * (t - at)) ** 2 + (sz - z - vz * (t - at)) ** 2;
    stt += (t - tMean) ** 2;
  }
  const speedSe = Math.sqrt(rss / Math.max(n - 2, 1) / stt);
  const out = { x, z, vx, vz, speedSe, ttc: Infinity, missM: Infinity, missX: x };
  const speedSq = vx * vx + vz * vz;
  if (speedSq < C.GROUND_MIN_SPEED_M_S ** 2) return out;
  const t = -(x * vx + z * vz) / speedSq;
  if (t <= 0) return out;
  out.ttc = Math.min(t, C.TTC_MAX_CLAMP_SEC);
  out.missX = x + vx * t;
  out.missM = Math.hypot(out.missX, z + vz * t);
  return out;
}

// 以 TTC 與預測落點估算 0-100 的碰撞可能性
export function collisionProbability({ ttc, predictedX, objectWidth, frameWidth, pathRatio, maxTtc,
                                       centerX = null }) {
  if (!Number.isFinite(ttc) || ttc > maxTtc) return 0;
  const cx = centerX == null ? frameWidth / 2 : centerX;
  const timeScore = 1 - ttc / Math.max(maxTtc, 1e-6);
  const reach = frameWidth * pathRatio / 2 + Math.max(1, objectWidth / 2);
  const lateralScore = Math.max(0, 1 - Math.abs(predictedX - cx) / reach);
  return Math.round(Math.max(0, Math.min(100, timeScore * lateralScore * 100)) * 10) / 10;
}

// ============================================================
// 多線索距離估測
// ============================================================
// 焦距以長邊 FRAME_WIDTH 的畫面校正；畫面縮放時等比例換算。
// 手機直拿時畫面是 480×640：感光元件還是同一個，要看長邊，用寬邊換算距離會少算 1/4。
export function focalPx(frameWidth, frameHeight = 0) {
  return C.CAMERA_FOCAL_LENGTH_PX * Math.max(frameWidth, frameHeight) / C.FRAME_WIDTH;
}
// 用像素或「佔畫面幾成」寫的門檻，其實代表一段距離或一個角度，是在焦距 THRESHOLD_FOCAL_PX 的鏡頭下調的。
// 框的大小跟焦距成正比：換了鏡頭（實拍校正後 700 → 430）要乘上這個比例，門檻代表的距離才不變；面積類的門檻乘平方
export function focalScale() {
  return C.THRESHOLDS_FOLLOW_FOCAL ? C.CAMERA_FOCAL_LENGTH_PX / C.THRESHOLD_FOCAL_PX : 1;
}

// 鏡頭水平架設時，畫面最下緣看到的地面離使用者多遠（公尺）
export function groundDistanceM(frameWidth, frameHeight) {
  return C.CAMERA_HEIGHT_CM / 100 * focalPx(frameWidth, frameHeight) / Math.max(frameHeight / 2, 1);
}

// 物體底邊落在地面上時，由它在畫面中的高度推算距離（只在地平線以下有效）
export function groundPlaneDistanceM(footY, frameWidth, frameHeight) {
  const below = footY - frameHeight / 2;
  if (below <= 1) return Infinity;
  return C.CAMERA_HEIGHT_CM / 100 * focalPx(frameWidth, frameHeight) / below;
}

// 深度圖的距離基準：地面基準帶中央那一列地面的距離
export function groundReferenceDistanceM(frameWidth, frameHeight) {
  return groundPlaneDistanceM(frameHeight * (1 - C.GROUND_STRIP_RATIO / 2), frameWidth, frameHeight);
}

// 邊界框碰到哪幾個畫面邊緣：回傳 "top" / "bottom" / "left" / "right" 的 Set
export function truncationSides(box, frameWidth, frameHeight, margin = C.TRUNCATION_MARGIN_PX) {
  const [x1, y1, x2, y2] = box;
  const sides = new Set();
  if (y1 <= margin) sides.add("top");
  if (y2 >= frameHeight - margin) sides.add("bottom");
  if (x1 <= margin) sides.add("left");
  if (x2 >= frameWidth - margin) sides.add("right");
  return sides;
}

// 遮罩面積 ÷ 邊界框面積 明顯低於該類別完整入鏡時的常態值，視為被擋住
export function isOccluded(rawLabel, maskFill) {
  const normal = C.FULL_VIEW_MASK_FILL[rawLabel];
  return normal != null && maskFill < normal * C.OCCLUSION_RATIO;
}

// 比例法：面積與距離平方成反比，以「行人佔 PROXIMITY_ORANGE_RATIO 時約 2 公尺」為基準
export function ratioDistanceM(occupancyRatio, scale = 1.0) {
  if (occupancyRatio <= 0) return Infinity;
  return C.RATIO_REFERENCE_DISTANCE_M * Math.sqrt(C.PROXIMITY_ORANGE_RATIO * scale / occupancyRatio);
}

export function ratioFromDistance(distanceM, scale = 1.0) {
  if (!Number.isFinite(distanceM) || distanceM <= 0) return 0;
  return C.PROXIMITY_ORANGE_RATIO * scale * (C.RATIO_REFERENCE_DISTANCE_M / distanceM) ** 2;
}

// 針孔公式 d = f × H ÷ h
export function pinholeDistanceM(rawLabel, heightPx, frameWidth, frameHeight = 0) {
  const realCm = C.CLASS_REAL_HEIGHT_CM[rawLabel];
  if (realCm == null || heightPx <= 1) return Infinity;
  return focalPx(frameWidth, frameHeight) * realCm / 100 / heightPx;
}

// 深度圖（相對逆深度，越大越近）：d = 地面距離 × 地面逆深度 ÷ 物體逆深度
export function depthDistanceM(disparity, groundDisparity, groundM) {
  if (disparity <= 0 || groundDisparity <= 0) return Infinity;
  return groundM * groundDisparity / disparity;
}

// 多個 [距離, 權重] 依權重加權平均；無效的略過，全部無效回傳無限大
export function fuseDistance(estimates) {
  const valid = estimates.filter(([d, w]) => w > 0 && Number.isFinite(d) && d > 0);
  const total = valid.reduce((s, [, w]) => s + w, 0);
  if (total <= 0) return Infinity;
  return valid.reduce((s, [d, w]) => s + d * w, 0) / total;
}

// 回傳 [融合距離, 是否被遮擋, 截斷的邊, 兩個獨立來源是否一致（可以念出公尺數）]
export function distanceEstimates(rawLabel, box, occupancyRatio, maskFill, frameWidth, frameHeight,
                                  depthM = Infinity, scale = 1.0) {
  const sides = truncationSides(box, frameWidth, frameHeight);
  const occluded = isOccluded(rawLabel, maskFill);
  const ratioW = C.FUSION_WEIGHT_RATIO * (occluded || sides.size ? C.FUSION_UNRELIABLE_WEIGHT : 1);
  // 上下被切掉時框高不是真正的高度；物體已經很近，而深度圖近處飽和會讀得太遠
  const cutVertically = sides.has("top") || sides.has("bottom");
  const pinholeM = cutVertically || occluded ? Infinity : pinholeDistanceM(rawLabel, box[3] - box[1], frameWidth, frameHeight);
  const agrees = Number.isFinite(pinholeM) && Number.isFinite(depthM) && depthM > 0
    && Math.max(pinholeM, depthM) / Math.min(pinholeM, depthM) <= C.DISTANCE_AGREE_RATIO;
  // 整個人都看得到時不用面積：地磚實測面積換算的公尺數拉低約 15%，框高單獨用誤差約 2%（程式/dist_check.py）。
  // 汽車、卡車也一樣：拿同一格的行人當尺，混面積會少報約兩成，只用框高中位差 3%（程式/vehicle_dist.py，27 台）。機車混面積反而較準，照舊
  const heightOnly = ["person", "car", "truck"].includes(rawLabel) && Number.isFinite(pinholeM) && !sides.size;
  let fused = fuseDistance([
    [ratioDistanceM(occupancyRatio, scale), heightOnly ? 0 : ratioW],
    [pinholeDistanceM(rawLabel, box[3] - box[1], frameWidth, frameHeight), cutVertically ? 0 : C.FUSION_WEIGHT_PINHOLE],
    [depthM, cutVertically ? 0 : C.FUSION_WEIGHT_DEPTH],
  ]);
  // 腳已出畫面：一定比畫面最下緣看到的地面還近
  if (sides.has("bottom")) fused = Math.min(fused, groundDistanceM(frameWidth, frameHeight));
  return [fused, occluded, sides, agrees];
}

// 距離分級用的面積比例；遮擋或截斷時改用融合距離反推的比例（取較大者）
export function effectiveOccupancy(occupancyRatio, fusedM, occluded, sides, scale = 1.0) {
  if (occluded || sides.size) return Math.max(occupancyRatio, ratioFromDistance(fusedM, scale));
  return occupancyRatio;
}

// ============================================================
// 深度圖：靜態障礙（頭部高度障礙、柱子、牆）
// ============================================================
// disparity：{data: Float32Array, width, height}，相對逆深度（越大越近）
// exclude：與 disparity 同大小的 Uint8Array，1 的像素不分析（YOLO 已追蹤的物體）
// 座標都以深度圖本身為準；回傳 [{kind, distanceM, box, centerX, coverage}]
export function findDepthHazards(disparity, pathCenterX, pathRatio = C.COLLISION_ZONE_RATIO, exclude = null,
                                 alertDistanceM = C.STATIC_ALERT_DISTANCE_M) {
  const { data, width: w, height: h } = disparity;
  const groundTop = Math.floor(h * (1 - C.GROUND_STRIP_RATIO));
  const ground = [];
  for (let y = groundTop; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!exclude || !exclude[i]) ground.push(data[i]);
    }
  }
  if (ground.length < w * (h - groundTop) * 0.25) return [];   // 地面幾乎都被擋住
  const groundDisp = median(ground);
  if (!(groundDisp > 0)) return [];
  const groundM = groundReferenceDistanceM(w, h);
  // Depth Anything 輸出的是相對值，近處會飽和，不是嚴格與距離成反比：
  // 實測 2 公尺的人約為地面基準的 1.13 倍，用反比換算要 1.9 倍，等於走到約 1 公尺才會響
  const nearDisp = groundDisp * C.STATIC_NEAR_RATIO;

  const half = w * pathRatio / 2;
  const x0 = Math.floor(Math.max(0, pathCenterX - half));
  const x1 = Math.floor(Math.min(w, pathCenterX + half));
  const split = Math.floor(h * C.OVERHEAD_BAND_RATIO);
  const bands = { upper: [0, split], lower: [split, groundTop] };
  const found = {};
  for (const [band, [y0, y1]] of Object.entries(bands)) {
    const size = (y1 - y0) * (x1 - x0);
    if (size <= 0) continue;
    const nearValues = [];
    let validCount = 0, minX = Infinity, minY = Infinity, maxX = -1, maxY = -1, sumX = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = y * w + x;
        if (exclude && exclude[i]) continue;
        validCount++;
        if (data[i] < nearDisp) continue;
        nearValues.push(data[i]);
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        sumX += x;
      }
    }
    if (!validCount) continue;
    const coverage = nearValues.length / size;
    if (coverage < C.STATIC_MIN_AREA_RATIO) continue;
    found[band] = {
      // 同樣因為飽和，換算出來的距離會偏遠；已經判定夠近，就不能回報得比警示距離還遠
      distanceM: Math.min(alertDistanceM, depthDistanceM(median(nearValues), groundDisp, groundM)),
      box: [minX, minY, maxX + 1, maxY + 1],
      centerX: sumX / nearValues.length,
      coverage,
    };
  }
  if (found.lower) {
    const hazard = { ...found.lower, kind: "obstacle" };
    if (found.upper) {            // 上下都有：柱子或牆，框住整段
      const up = found.upper;
      hazard.box = [Math.min(up.box[0], hazard.box[0]), up.box[1],
                    Math.max(up.box[2], hazard.box[2]), hazard.box[3]];
      hazard.distanceM = Math.min(up.distanceM, hazard.distanceM);
    }
    return [hazard];
  }
  // 牆或櫃子貼在面前時，畫面最下面也是它，跟自己比不會比較近；改看地面有沒有往前延伸（正常路面越往上越遠）
  const y0 = Math.floor(h * 0.6), y1 = Math.floor(h * 0.7), mid = [];
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (!exclude || !exclude[y * w + x]) mid.push(data[y * w + x]);
  if (mid.length > (y1 - y0) * (x1 - x0) * 0.5 && median(mid) >= groundDisp * C.STATIC_FILL_RATIO)
    return [{ kind: "obstacle", distanceM: Math.min(alertDistanceM, groundM), box: [x0, y0, x1, h], centerX: (x0 + x1) / 2, coverage: 1 }];
  if (found.upper) return [{ ...found.upper, kind: "overhead" }];
  return [];
}

// ============================================================
// 警示音（倒車雷達模式）
// ============================================================
export const BEEP_LEVELS = ["far", "near", "close"];   // 由慢到急

export function beepLevel(distanceM, imminent = false) {
  if (imminent || distanceM <= C.BEEP_CLOSE_M) return "close";
  if (distanceM <= C.BEEP_NEAR_M) return "near";
  return "far";
}

// 回傳 [頻率 Hz, 響聲毫秒, 間隔毫秒]；音高固定，只有節奏不同
export function beepPattern(level) {
  const [on, off] = C.BEEP_RHYTHM[level];
  return [C.BEEP_FREQ_HZ, on, off];
}

// 框貼著 side（"left"/"right"）邊時，沒被切的內側邊是不是正往畫面外移（Theil–Sen 斜率，像素/秒）。
// 樣本格式同 trajHistory：[t, 中心x(已扣手機轉動), …, 高, 寬, …]
export function exitingFrame(win, side, now) {
  const pts = win.filter(p => now - p[0] <= C.SI_EXIT_WINDOW_SEC)
    .map(p => [p[0], side === "right" ? p[1] - p[4] / 2 : -(p[1] + p[4] / 2)]);   // 往外為正
  if (pts.length < 3) return false;
  const slopes = [];
  for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++)
    if (pts[j][0] > pts[i][0]) slopes.push((pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0]));
  return slopes.length > 0 && median(slopes) > C.SI_EXIT_EDGE_PX_S;
}
