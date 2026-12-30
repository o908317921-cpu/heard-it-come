// YOLO 分割 + ByteTrack 追蹤 + 每個物體的危險判斷，以及深度圖的靜態障礙偵測（對應 blindnav/detector.py）。
import { C, classLabel } from "./config.js";
import {
  classifyApproach, classifyGrowth, classifyProximity, collisionProbability, combinedRiskPct, computeIou,
  depthDistanceM, distanceEstimates, dropStaleSpeed, effectiveOccupancy, expectedGrowth, estimatePersonDistanceCm, findDepthHazards, median,
  groundApproach, groundPoint, groundPointByHeight, groundPlaneDistanceM, focalPx, groundReferenceDistanceM, lateralRate, lateralToSpeedPct, hitRadiusM, linearSlope, loomingDhDt, loomingRate, predictCollision,
  exitingFrame, focalScale, regressionWindow, relativeVelocity, rideOn, rideOnZoom, scaleInvariantLanding, speedStale, speedTrusted, trajectoryOnCourse, truncationSides,
} from "./analysis.js";
import { maskElongation } from "./yolo.js";
import { ByteTracker } from "./tracker.js";
import { CameraMotionEstimator } from "./motion.js";
import { HybridJudge } from "./hybrid.js";
import { riskFromLevel } from "./alerts.js";
import { SceneCues, findCones, findGroundSteps } from "./scene.js";

// ============================================================
// 影像小工具
// ============================================================
// RGBA → 灰階，同時回傳平均亮度與亮度標準差
export function toGray(rgba, w, h) {
  const gray = new Uint8Array(w * h);
  let sum = 0, squares = 0;
  for (let i = 0, n = w * h; i < n; i++) {
    const v = (rgba[i * 4] * 299 + rgba[i * 4 + 1] * 587 + rgba[i * 4 + 2] * 114) / 1000;
    gray[i] = v;
    sum += v;
    squares += v * v;
  }
  const brightness = sum / (w * h);
  return { gray, brightness, contrast: Math.sqrt(Math.max(0, squares / (w * h) - brightness * brightness)) };
}

// 拉普拉斯變異數（清晰度）：只算 box 範圍內，不被畫面其他清楚的區域稀釋；step 用來跳格加速
export function laplacianVariance(gray, w, h, box = [0, 0, w, h], step = 1) {
  const x1 = Math.max(1, box[0]), y1 = Math.max(1, box[1]);
  const x2 = Math.min(w - 1, box[2]), y2 = Math.min(h - 1, box[3]);
  if (x2 - x1 < 5 || y2 - y1 < 5) return 9999;
  let n = 0, sum = 0, sq = 0;
  for (let y = y1; y < y2; y += step) {
    for (let x = x1; x < x2; x += step) {
      const i = y * w + x;
      const v = gray[i - w] + gray[i + w] + gray[i - 1] + gray[i + 1] - 4 * gray[i];
      n++; sum += v; sq += v * v;
    }
  }
  const mean = sum / n;
  return sq / n - mean * mean;
}

function horizontalPosition(box, frameWidth) {
  const ratio = (box[0] + box[2]) / 2 / frameWidth;
  if (ratio < 0.4) return "left";
  if (ratio > 0.6) return "right";
  return "center";
}

const shiftMask = (mask, dx, dy) => (mask ? { ...mask, x: mask.x + dx, y: mask.y + dy } : mask);

// 遮罩畫進深度圖大小的排除圖（1 = YOLO 已追蹤的物體，不算靜態障礙）
function paintMask(exclude, dw, dh, sx, sy, mask, box) {
  if (!mask) {
    for (let y = Math.max(0, Math.floor(box[1] * sy)); y < Math.min(dh, Math.ceil(box[3] * sy)); y++) {
      exclude.fill(1, y * dw + Math.max(0, Math.floor(box[0] * sx)), y * dw + Math.min(dw, Math.ceil(box[2] * sx)));
    }
    return;
  }
  const y0 = Math.max(0, Math.floor(mask.y * sy)), y1 = Math.min(dh, Math.ceil((mask.y + mask.gh * mask.cell) * sy));
  const x0 = Math.max(0, Math.floor(mask.x * sx)), x1 = Math.min(dw, Math.ceil((mask.x + mask.gw * mask.cell) * sx));
  for (let y = y0; y < y1; y++) {
    const gy = Math.floor(((y + 0.5) / sy - mask.y) / mask.cell);
    if (gy < 0 || gy >= mask.gh) continue;
    for (let x = x0; x < x1; x++) {
      const gx = Math.floor(((x + 0.5) / sx - mask.x) / mask.cell);
      if (gx >= 0 && gx < mask.gw && mask.data[gy * mask.gw + gx]) exclude[y * dw + x] = 1;
    }
  }
}

// 同一類別、重疊度過高的偵測只保留一個：優先保留 YOLO 真正看到的，其次保留面積大的
export function deduplicateDetections(dets, iouThreshold = C.DEDUP_IOU_THRESHOLD) {
  if (dets.length <= 1) return dets;
  const ordered = [...dets].sort((a, b) =>
    (Number(!b.predicted) - Number(!a.predicted)) || (b.realArea - a.realArea));
  const kept = [];
  for (const d of ordered) {
    if (!kept.some(k => classLabel(k.rawLabel) === classLabel(d.rawLabel) && computeIou(d.box, k.box) > iouThreshold)) kept.push(d);
  }
  return kept;
}

// ============================================================
// 核心偵測 / 追蹤 / 危險判斷
// ============================================================
// a 的框有多少比例被 b 蓋住
function overlapRatio(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / Math.max(1, (a[2] - a[0]) * (a[3] - a[1]));
}

// 最後看到時框貼著左或右邊、而且正往外移：人已經從側邊走出畫面（EXIT_SIDE_NO_HOLD）
function leftThroughSide(track, w) {
  const [x1, , x2] = track.box;
  const side = x1 <= 1 && x2 < w - 1 ? "left" : x2 >= w - 1 && x1 > 1 ? "right" : null;
  return !!side && exitingFrame(track.trajHistory ?? [], side, track.lastSeen);
}

export class HazardDetector {
  // yolo：YoloSegmenter；depth：DepthWorker 或 null（關閉頭部高度障礙偵測）
  constructor(yolo, depth = null) {
    this.yolo = yolo;
    this.depth = depth;
    this.tracker = new ByteTracker();
    this.motionEstimator = new CameraMotionEstimator();
    this.reset();
  }

  // Heard It Come：載入混合系統（數學＋AI）。spec＝models/hybrid-model.json；null＝只用原本的數學判斷
  useHybrid(spec) { this.hybrid = spec ? new HybridJudge(spec) : null; }

  reset() {
    if (this.hybrid) this.hybrid = new HybridJudge(this.hybrid.spec);   // 換畫面尺寸、重新開始：舊軌跡不能用
    this.trackedObjects = new Map();
    this.lastZoom = -Infinity;
    this.riders = new Map();          // 軌跡編號 → 最近有沒有壓在兩輪車上（riderLabel）
    this.recentStates = new Map();    // 剛被放掉的物體狀態（EXIT_HOLD_KEEPS_HISTORY）
    this.frameIndex = 0;
    this.lastDetectTs = null;
    this.tracker.reset();
    this.motionEstimator.reset();
    this.cameraMotion = { vx: 0, vy: 0, offsetX: 0, offsetY: 0, source: "none", pathCenterX: null };
    this.staticHazards = [];
    this.staticState = new Map();
    this.cone = { hits: 0, lastSeen: -Infinity };
    this.groundBlockedAt = -Infinity;
    this.groundBlocked = false;
    this.lastDepthTs = null;
    this.depthBoxes = new Map();      // 送去算深度的時間 → 當時物體的位置
    this.brightness = 255;
    this.blank = false;
    this.lastDetectMs = 0;
    this.signals = [];
    this.tiltOk = true;               // 手機沒有明顯朝天或朝地（app.js 依加速度計設定；沒有感測器時視為正常）
    this.groundFlatAt = -Infinity;    // 深度圖最後一次確認「前方是平地」的時間：斑馬線只在這時候判斷
    this.scene = new SceneCues();
    this.sceneSpeech = [];            // 這一幀要念的紅綠燈／斑馬線
  }

  // 用最近的追蹤速度推算物體目前位置：兩次 YOLO 之間，以及 YOLO 漏抓時暫留
  predictDetections(w, h, now, trackIds = null) {
    const predicted = [];
    for (const [trackId, track] of this.trackedObjects) {
      if (trackIds && !trackIds.has(trackId)) continue;
      // 物體自己的速度（已扣掉鏡頭轉動）＋鏡頭轉動造成的畫面位移 = 畫面上的位移
      const dt = Math.max(0, now - track.time);
      const dx = (track.vx + this.cameraMotion.vx) * dt;
      const dy = (track.vy + this.cameraMotion.vy) * dt;
      const [x1, y1, x2, y2] = track.box;
      const box = [
        Math.max(0, Math.min(w - 1, Math.trunc(x1 + dx))),
        Math.max(0, Math.min(h - 1, Math.trunc(y1 + dy))),
        Math.max(1, Math.min(w, Math.trunc(x2 + dx))),
        Math.max(1, Math.min(h, Math.trunc(y2 + dy))),
      ];
      if (box[2] <= box[0] || box[3] <= box[1]) continue;
      predicted.push({
        trackId, rawLabel: track.rawLabel, label: track.label, box, realArea: track.realArea,
        mask: shiftMask(track.mask, dx, dy), blurScore: track.blurScore, isBlurry: track.isBlurry,
        elongation: track.elongation, maskQuality: track.maskQuality, predicted: true,
      });
    }
    return predicted;
  }

  // 一次 YOLO + 追蹤；YOLO 這次沒回傳、但剛消失不久的物體用預測位置暫留
  async detect(frame, gray, now) {
    const { canvas, width: w, height: h } = frame;
    const started = performance.now();
    // 整體畫面偏模糊時先銳化再送進 YOLO（每隔一格取樣即可估計清晰度）
    const globalBlur = laplacianVariance(gray, w, h, [0, 0, w, h], 2);
    const raw = await this.yolo.detect(canvas, w, h, { sharpen: globalBlur < C.GLOBAL_BLUR_SHARPEN_THRESHOLD });
    this.lastDetectMs = performance.now() - started;
    // 紅綠燈不是會撞上的東西：不進追蹤與碰撞判斷，只交給 SceneCues 看顏色
    this.signals = raw.filter(d => d.rawLabel === "traffic light" && d.score >= C.SIGNAL_MIN_CONF);
    // v3.10：框高超過畫面六成的人已經在面前，第一次看到就算數，不等連續三次（慢的手機三次要 0.6 秒）
    for (const d of raw) d.near = d.rawLabel === "person" && d.box[3] - d.box[1] >= 0.6 * h;
    for (const d of raw) {
      d.nearBike = d.rawLabel === "motorcycle" && d.score >= C.NEAR_BIKE_CONF
        && d.box[3] >= C.NEAR_BIKE_FOOT * h && d.box[2] - d.box[0] >= C.NEAR_BIKE_WIDTH * w;
      if (d.rawLabel === "motorcycle" && d.box[3] >= C.BIKE_INSTANT_FOOT * h && d.score >= (d.nearBike ? C.NEAR_BIKE_INSTANT_CONF : C.BIKE_INSTANT_CONF)) d.near = true;
    }
    // 實驗三（消融）ABLATE_GMC：配對前不扣掉鏡頭轉動
    const tracked = this.tracker.update(raw.filter(d => d.rawLabel !== "traffic light"), now, C.ABLATE_GMC ? { vx: 0, vy: 0 } : this.cameraMotion);

    const detections = [];
    for (const { id: trackId, det } of tracked) {
      const rawLabel = det.rawLabel;
      // 新物體要達到該類別的信心門檻才開始追蹤；已在追蹤中的物體即使這一幀信心度較低也延續
      if (!this.trackedObjects.has(trackId) && !det.nearBike && det.score < (C.CLASS_CONF_THRESHOLDS[rawLabel] ?? C.TRACK_NEW_CONF)) continue;
      const [x1, y1, x2, y2] = det.box;
      const bw = Math.max(1, x2 - x1), bh = Math.max(1, y2 - y1), aspect = bw / bh;
      if (!this.trackedObjects.has(trackId)) {
        if (bh < C.MIN_BOX_HEIGHT_RATIO * focalScale() * h) continue;
        // 常識檢查：地面上的東西不會在天上（鏡頭大致水平時，它們的底邊都在地平線以下）
        if (y2 < C.GROUND_MIN_FOOT_RATIO * h) continue;
      }
      // 用長寬比排除明顯不合理的分類（例如細長人形被誤判成機車）
      // v3.6：被畫面左右邊切到時只看得到一部分，框本來就窄，不檢查下限；以前會把從旁邊開來的車整台丟掉
      const sideCut = x1 <= 2 || x2 >= w - 3;
      if (rawLabel === "person" && aspect > 1.8) continue;
      if (rawLabel === "motorcycle" && (aspect < 0.45 && !sideCut || aspect > 3.2)) continue;
      if (rawLabel === "bicycle" && (aspect < 0.4 && !sideCut || aspect > 3.2)) continue;
      // 公車正面寬 2.5、高 3.2 m，比例 0.78，側邊被畫面切到時更窄：v3.5 以前下限設 0.8，正面開來、停在旁邊的公車都會被丟掉
      if ((rawLabel === "car" || rawLabel === "truck" || rawLabel === "bus") && aspect < 0.35 && !sideCut) continue;

      const mask = this.yolo.buildMask(det);
      if (!mask) continue;
      const blurScore = laplacianVariance(gray, w, h, det.box);
      const maskQuality = mask.area / Math.max(1, bw * bh);
      if (rawLabel === "motorcycle" && maskQuality < 0.18) continue;
      if (rawLabel === "person" && aspect > 1.5 && maskQuality < 0.22) continue;
      detections.push({
        trackId, rawLabel, label: classLabel(det.name ?? rawLabel), box: det.box, realArea: mask.area, mask,
        blurScore, isBlurry: blurScore < C.BLUR_VAR_THRESHOLD, elongation: maskElongation(mask), maskQuality,
      });
    }

    const bikes = raw.filter(d => (d.rawLabel === "motorcycle" || d.rawLabel === "bicycle") && d.score >= C.RIDER_BIKE_CONF);
    for (const d of detections) if (d.rawLabel === "person") {
      const name = this.riderLabel(d, bikes, now);
      if (name !== classLabel("person")) d.label = name;      // 不是騎士就照投票出來的名字
    } else this.keepRiderName(d, now);
    await this.zoomRiders(canvas, detections, w, h, now);
    for (const [id, r] of this.riders) if (now - r.time > C.RIDER_HOLD_SEC) this.riders.delete(id);

    const seen = new Set(detections.map(d => d.trackId));
    const held = new Set();
    for (const [trackId, track] of this.trackedObjects) {
      if (!seen.has(trackId) && now - track.lastSeen <= C.TRACK_LOST_HOLD_SEC
          && !(C.EXIT_SIDE_NO_HOLD && leftThroughSide(track, w))) held.add(trackId);
    }
    return detections.concat(this.predictDetections(w, h, now, held));
  }

  // 挑一個還不確定的人放大再看。正在危險的時候不看：警報不能為了改名字晚一格
  async zoomRiders(canvas, detections, w, h, now) {
    if (!C.RIDER_ZOOM || !this.yolo.look || this.lastDetectMs > C.RIDER_ZOOM_MAX_MS || now - this.lastZoom < C.RIDER_ZOOM_GAP_SEC) return;
    for (const t of this.trackedObjects.values()) if (t.inCollisionZone && t.ttcSec <= C.TTC_DANGER_SEC) return;
    const wait = d => this.riders.get(d.trackId)?.nextZoom ?? -Infinity;
    const due = detections.filter(d => d.rawLabel === "person" && wait(d) <= now && d.box[3] - d.box[1] >= C.RIDER_ZOOM_MIN_H * h)
      .sort((a, b) => wait(a) - wait(b) || (b.box[3] - b.box[1]) - (a.box[3] - a.box[1]));      // 沒看過的先看，再來是大的
    if (!due.length) return;
    const d = due[0], r = this.riders.get(d.trackId);
    this.lastZoom = now;
    const bikes = (await this.yolo.look(canvas, d.box, w, h)).filter(b => (b.rawLabel === "motorcycle" || b.rawLabel === "bicycle") && b.score >= C.RIDER_ZOOM_CONF);
    const name = rideOnZoom(d.box, bikes);
    r.zoom = [...(r.zoom ?? []), name].slice(-3);
    const clear = rideOnZoom(d.box, bikes.filter(b => b.score >= C.RIDER_ZOOM_SURE));
    const hits = r.zoom.filter(Boolean), sure = !!clear || hits.length >= C.RIDER_ZOOM_HITS;
    r.misses = name ? 0 : (r.misses ?? 0) + 1;
    r.nextZoom = now + (sure ? 2 * C.RIDER_ZOOM_RETRY_SEC : name ? 0 : C.RIDER_ZOOM_RETRY_SEC * 2 ** (r.misses - 1));
    if (!sure || !name) return;
    r.name = hits.filter(z => z === "bicycle").length * 2 > hits.length ? "bicycle" : "motorcycle";
    r.until = now + C.RIDER_HOLD_SEC;
    d.label = classLabel(r.name);
  }

  // 騎在車上的人改叫那台車的名稱；看得不夠久就照舊叫行人
  riderLabel(det, bikes, now) {
    const r = this.riders.get(det.trackId) ?? { seen: [], name: null, until: -Infinity };
    this.riders.set(det.trackId, r);
    r.time = now;
    r.seen.push([now, rideOn(det.box, bikes)]);
    while (now - r.seen[0][0] > C.RIDER_WINDOW_SEC) r.seen.shift();
    const on = r.seen.filter(s => s[1]);
    if (on.length >= C.RIDER_MIN_HITS && on.length >= C.RIDER_MIN_SHARE * r.seen.length) {
      const bicycles = on.filter(s => s[1] === "bicycle").length;
      r.name = bicycles * 2 > on.length ? "bicycle" : "motorcycle";
      r.until = now + C.RIDER_HOLD_SEC;
    }
    return classLabel(now <= r.until ? r.name : "person");
  }

  // 已經認出是騎士的人，這一格 YOLO 改看成車子本身：投票的名字還是「行人」，會閃一下，所以沿用騎士的名字
  keepRiderName(det, now) {
    const r = this.riders.get(det.trackId);
    if (r && now <= r.until && det.label === classLabel("person")) det.label = classLabel(r.name);
  }

  // ------------------------------------------------------------
  // 靜態障礙：深度圖（樹枝、招牌、柱子）
  // ------------------------------------------------------------
  depthHazards(disp, detections, pathCenterX, w, h) {
    const { width: dw, height: dh } = disp;
    const sx = dw / w, sy = dh / h;
    const exclude = new Uint8Array(dw * dh);
    for (const d of detections) paintMask(exclude, dw, dh, sx, sy, d.mask, d.box);
    // 深度圖是幾百毫秒前的畫面算的，物體「當時」的位置也要挖掉
    for (const box of this.depthBoxes.get(this.lastDepthTs) || []) paintMask(exclude, dw, dh, sx, sy, null, box);
    for (const ts of [...this.depthBoxes.keys()]) if (this.lastDepthTs != null && ts < this.lastDepthTs) this.depthBoxes.delete(ts);
    const found = findDepthHazards(disp, pathCenterX * sx, C.COLLISION_ZONE_RATIO, exclude);
    let flat = false;
    // 地面高低差：前方已經有障礙物（牆、柱子）時不判斷，那時地面的直線本來就會斷掉
    if (C.STEP_ENABLED && this.tiltOk && !this.groundBlocked && !found.some(item => item.kind === "obstacle")) {
      const sides = {};
      const step = findGroundSteps(disp, pathCenterX * sx, exclude, C.COLLISION_ZONE_RATIO, sides);
      // 平地：每一條都看得到地面，而且沒有任何一條有高低差的跡象
      flat = !step && sides.groundSeen && !sides.anyEdge;
      const distanceM = step ? groundPlaneDistanceM(step.row / sy, w, h) : Infinity;
      if (step && distanceM <= C.STEP_ALERT_DISTANCE_M) found.push({ ...step, distanceM });
    }
    this.groundFlat = flat;
    return found.map(item => {
      const box = [Math.round(item.box[0] / sx), Math.round(item.box[1] / sy),
                   Math.round(item.box[2] / sx), Math.round(item.box[3] / sy)];
      return { kind: item.kind, label: C.STATIC_TEXT[item.kind], box, distanceM: item.distanceM,
               horizontalPosition: horizontalPosition(box, w), source: "depth" };
    });
  }

  // 連續 STATIC_CONFIRM_COUNT 次都看到才警示；消失超過 STATIC_RELEASE_SEC 才解除
  confirmStatic(found, now) {
    const seen = new Map(found.map(hz => [hz.kind, hz]));
    for (const [kind, hazard] of seen) {
      const state = this.staticState.get(kind) || { hits: 0, confirmed: false };
      Object.assign(state, { hits: state.hits + 1, lastSeen: now, hazard });
      if (state.hits >= C.STATIC_CONFIRM_COUNT) state.confirmed = true;
      this.staticState.set(kind, state);
    }
    for (const [kind, state] of [...this.staticState]) {
      if (seen.has(kind)) continue;
      state.hits = 0;
      if (now - state.lastSeen > C.STATIC_RELEASE_SEC) this.staticState.delete(kind);
    }
  }

  updateStatic(detections, now, pathCenterX, disp, depthFresh, w, h) {
    // 機車、汽車擋在腳前：看不到地面，車身邊緣會被當成台階（12-22 實拍）。太近時辨識常斷一兩秒，所以記住一下。只看車，前面有人時仍要報樓梯
    if (detections.some(d => ["motorcycle", "bicycle", "car", "bus", "truck"].includes(d.rawLabel) && d.box[3] >= h * C.STEP_BLOCK_BOTTOM_RATIO
        && d.box[0] < pathCenterX + w * C.COLLISION_ZONE_RATIO / 2 && d.box[2] > pathCenterX - w * C.COLLISION_ZONE_RATIO / 2)) this.groundBlockedAt = now;
    this.groundBlocked = now - this.groundBlockedAt < C.STEP_BLOCK_SEC;
    if (disp && depthFresh) {
      this.confirmStatic(this.depthHazards(disp, detections, pathCenterX, w, h), now);
      if (this.groundFlat) this.groundFlatAt = now; else this.groundFlatAt = -Infinity;
    } else if (this.staticState.size && !disp) {
      this.staticState.clear();   // 深度結果過期（例如模型停用）時不要一直警示舊障礙
    }
    this.staticHazards = [...this.staticState.values()].filter(s => s.confirmed).map(s => s.hazard);
    if (this.cone.hits >= C.STATIC_CONFIRM_COUNT && !this.staticHazards.some(hz => hz.kind === "obstacle")) this.staticHazards.push(this.cone.hazard);
  }

  // 擋在路上的交通錐（最近的一個）：連續幾次都看到才提醒，消失超過 STATIC_RELEASE_SEC 才解除
  updateCone(rgba, detections, now, pathCenterX, w, h) {
    if (now - this.cone.lastSeen > C.STATIC_RELEASE_SEC) this.cone = { hits: 0, lastSeen: -Infinity };
    if (!C.CONE_ENABLED) return;
    const f = focalPx(w, h);
    // 只看大小的話，45 公分的小錐會被當成很遠的大錐，走到面前都不響。有手機的俯仰角時，再用錐底落在地面哪裡算一次，取近的
    const ground = y => {
      const down = Math.atan((y - h / 2) / f) - (this.pitchDeg ?? NaN) * Math.PI / 180;
      return down > 0 ? C.CAMERA_HEIGHT_CM / 100 / Math.tan(down) : Infinity;
    };
    const near = findCones(rgba, w, h).map(box => ({ box, distanceM: Math.min(C.CONE_BODY_M * f / (box[3] - box[1]), ground(box[3])) })).filter(({ box, distanceM }) => {
      const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
      const inner = Math.max(0, box[0] - pathCenterX, pathCenterX - box[2]);
      return distanceM <= C.CONE_ALERT_DISTANCE_M && inner * distanceM / f <= C.CONE_PATH_HALF_M
        // 橘色衣服、車尾燈整塊都在框裡；底部比人的腳還低，是擺在人前面的錐
        && !detections.some(d => cx > d.box[0] && cx < d.box[2] && cy > d.box[1] && box[3] < d.box[3] + 0.1 * (box[3] - box[1]));
    }).sort((a, b) => a.distanceM - b.distanceM)[0];
    if (near) this.cone = { hits: this.cone.hits + 1, lastSeen: now, hazard: { kind: "obstacle", label: C.STATIC_TEXT.obstacle, ...near, horizontalPosition: horizontalPosition(near.box, w), source: "color" } };
    else if (this.cone.hits < C.STATIC_CONFIRM_COUNT) this.cone.hits = 0;
  }

  // 處理一幀。frame：{canvas, imageData, width, height}；now：秒；
  // gyro：手機陀螺儀 [偏航, 俯仰] 角速度（rad/s），沒有時傳 null 改用背景位移比對。
  // 回傳追蹤結果；靜態障礙放在 this.staticHazards
  async process(frame, now, gyro = null) {
    this.frameIndex++;
    const { width: w, height: h } = frame;
    const totalPixels = w * h;
    const { gray, brightness, contrast } = toGray(frame.imageData.data, w, h);
    this.brightness = brightness;
    this.blank = contrast < C.BLANK_FRAME_STD;      // 手指、衣服蓋住或整片過曝：下面不會辨識，警報規則要說出來

    // 相機自體運動：背景要排除上一幀的物體，否則物體的運動會被當成鏡頭轉動
    const motion = this.motionEstimator.update(gray, w, h, now, {
      excludeBoxes: [...this.trackedObjects.values()].map(t => t.box), gyro, pathRatio: C.COLLISION_ZONE_RATIO,
    });
    this.cameraMotion = motion;
    const pathCenterX = motion.pathCenterX;

    // 深度圖在背景執行緒計算，這裡只拿最新、還沒過期的結果
    let disp = null, depthFresh = false;
    // 全黑或幾乎沒有內容的畫面（鏡頭被擋住）：深度模型一樣會算出東西，不能拿來說「頭上有障礙」
    const unseeing = brightness < C.CAMERA_BLOCKED_MEAN || this.blank;
    if (this.depth && this.depth.available && !unseeing) {
      if ((this.frameIndex % C.DEPTH_INTERVAL === 1 || C.DEPTH_INTERVAL <= 1) && now - (this.lastDepthSubmit ?? -Infinity) >= C.DEPTH_MIN_INTERVAL_SEC
          && this.depth.submit(frame.canvas, w, h, now) && (this.lastDepthSubmit = now)) {
        this.depthBoxes.set(now, [...this.trackedObjects.values()].map(t => t.box));
      }
      const latest = this.depth.latest(now);
      if (latest) {
        disp = latest.disp;
        depthFresh = latest.ts !== this.lastDepthTs;
        this.lastDepthTs = latest.ts;
      }
    }
    const groundM = groundReferenceDistanceM(w, h);

    const detectionFrame = this.frameIndex === 1 || this.frameIndex % C.DETECTION_INTERVAL === 0
      || this.lastDetectTs == null || now - this.lastDetectTs >= C.DETECTION_MAX_GAP_SEC;
    let current;
    if (this.blank) {
      // 這種幀沒有任何資訊（鏡頭被遮住、掉幀），不算漏抓，物體用預測位置暫留
      const held = new Set();
      for (const [trackId, track] of this.trackedObjects) {
        if (now - track.lastSeen <= C.TRACK_LOST_HOLD_SEC) held.add(trackId);
      }
      current = this.predictDetections(w, h, now, held);
    } else if (detectionFrame || !this.trackedObjects.size) {
      this.lastDetectTs = now;
      current = await this.detect(frame, gray, now);
    } else {
      current = this.predictDetections(w, h, now);     // 非偵測幀用追蹤預測，降低運算量
    }
    current = deduplicateDetections(current).filter(d => d.realArea / totalPixels >= C.RELEVANCE_MIN_OCCUPANCY_RATIO * focalScale() ** 2);

    // 地面基準：畫面最下方挖掉物體的部分；走到很近時腳會蓋住地面，不能拿物體當基準
    let groundDisp = null;
    if (disp) {
      const top = Math.floor(disp.height * (1 - C.GROUND_STRIP_RATIO));
      const sx = disp.width / w, sy = disp.height / h, pixels = [];
      for (let y = top; y < disp.height; y++) {
        for (let x = 0; x < disp.width; x++) {
          const inBox = current.some(d => x >= d.box[0] * sx && x < d.box[2] * sx && y >= d.box[1] * sy && y < d.box[3] * sy);
          if (!inBox) pixels.push(disp.data[y * disp.width + x]);
        }
      }
      if (pixels.length >= (disp.height - top) * disp.width * 0.25) groundDisp = median(pixels);
    }

    const updated = new Map();
    const results = [];
    for (const det of current) {
      const trackId = det.trackId;
      let prev = this.trackedObjects.get(trackId);
      // 走出畫面不暫留框，但同一個編號短時間內又被看到：多半是鏡頭左右擺讓貼邊的人看起來在往外走，又剛好漏抓一幀。接回原本的歷史
      if (!prev && C.EXIT_HOLD_KEEPS_HISTORY) {
        const old = this.recentStates.get(trackId);
        if (old && now - old.lastSeen <= C.TRACK_LOST_HOLD_SEC) prev = old;
      }
      const isPredicted = !!det.predicted;
      const maskReliable = det.maskQuality > C.MASK_QUALITY_MIN_RATIO;
      const motionBlurConfirmed = det.isBlurry && det.elongation > C.ELONGATION_THRESHOLD;
      const [x1, y1, x2, y2] = det.box;
      const footX = (x1 + x2) / 2, footY = y2;   // 落地點：物體與地面接觸的位置，用來算軌跡
      const height = Math.max(1, y2 - y1);
      let distanceSpeedCmS = 0, approachState = "stable";
      let smoothSpeed, growthRefArea, growthRefTime, debounceCnt, prevState, usedArea, displayMask;
      let stableArea, stableMask, trajHistory, lastSeen, maskRejects = 0, jumpCount = prev ? prev.jumpCount : 0, skipSample = false, trackRestarted = false, hidden = false;
      // 框的大小跟上一次差太多（高或寬）：多半是這一幀框錯了，面積、距離分級也不能照這一幀算
      const lastSample = prev && !isPredicted ? prev.trajHistory[prev.trajHistory.length - 1] : null;
      const allowed = C.SCALE_JUMP_PER_SEC * (lastSample ? now - lastSample[0] : 0);
      // 本來就在快速靠近的，下一格應該變大這麼多（只放寬變大的方向）
      const grows = lastSample ? expectedGrowth(prev.ttcSec + prev.time - lastSample[0], now - lastSample[0]) : 0;
      const tooFar = (size, last, base) => { const r = Math.log(size / Math.max(1, last)); return r > base + allowed + grows || r < -base - allowed; };
      const jumped = !!lastSample && (tooFar(height, lastSample[3], C.SCALE_JUMP_BASE) || tooFar(x2 - x1, lastSample[4], C.WIDTH_JUMP_BASE));

      if (!prev) {
        smoothSpeed = 0;
        growthRefArea = det.realArea; growthRefTime = now;
        debounceCnt = 0; prevState = "GREEN";
        usedArea = stableArea = det.realArea;
        displayMask = stableMask = det.mask;
        trajHistory = [];
        lastSeen = now;
        prev = null;
      } else {
        // 遮罩穩定度守門：面積相對上一次「穩定值」暴增/暴縮，且沒有動態模糊佐證時，
        // 視為分割雜訊（例如頭髮邊界抖動），沿用上一次穩定的遮罩形狀與面積。
        const areaRatio = det.realArea / Math.max(1, prev.stableArea);
        // 兩格隔越久、本來就越靠近，面積能變的量越大（面積＝長度平方，所以乘 2）。只用固定的 1.5 倍時，每秒 2 格的手機會把正常走近的人當成框錯
        const abruptJump = areaRatio > Math.max(1 + C.MASK_STABILITY_JUMP_RATIO, Math.exp(2 * (C.SCALE_JUMP_BASE + allowed + grows)))
          || areaRatio < Math.min(1 - C.MASK_STABILITY_JUMP_RATIO, Math.exp(-2 * (C.SCALE_JUMP_BASE + allowed)));
        let trust = maskReliable && !(abruptJump && !motionBlurConfirmed) && !jumped;
        maskRejects = prev.maskRejects;
        if (!isPredicted) {
          if (!trust && maskRejects < C.MASK_MAX_REJECTS) maskRejects++;
          else { trust = true; maskRejects = 0; }
        }
        const observedArea = trust ? det.realArea : prev.stableArea;
        displayMask = trust ? det.mask : shiftMask(prev.stableMask, (x1 - prev.box[0]), (y1 - prev.box[1]));
        stableArea = observedArea; stableMask = displayMask;

        // 面積變化率（%/秒）只在兩次「真正 YOLO 偵測」之間計算，避免預測幀造成假尖峰
        growthRefArea = prev.growthRefArea; growthRefTime = prev.growthRefTime;
        const growthDt = now - growthRefTime;
        if (!isPredicted && growthDt > 0.02) {
          const rawGrowth = ((observedArea - growthRefArea) / Math.max(1, growthRefArea)) / growthDt;
          smoothSpeed = (1 - C.EMA_ALPHA) * prev.smoothSpeed + C.EMA_ALPHA * rawGrowth;
          growthRefArea = observedArea; growthRefTime = now;
        } else {
          smoothSpeed = prev.smoothSpeed;
        }
        debounceCnt = prev.debounceCnt;
        prevState = prev.state;
        usedArea = observedArea;
        lastSeen = isPredicted ? prev.lastSeen : now;
        trajHistory = prev.trajHistory;
      }

      // 軌跡回歸：落地點先扣掉鏡頭轉動的累積位移；時間窗取近 1 秒或近 8 次偵測（較短者），至少 3 次。
      // 預測幀的框高只是沿用舊值，當成樣本會把 dh/dt 拉低、TTC 高估，所以只記真正偵測到的框。
      // 人多時的兩種假靠近：被前面的人擋住（框忽大忽小）、追蹤把兩個人搞混（框高瞬間跳變）。都不是真的靠近
      const occludedByFront = current.some(other => other !== det && !other.predicted
        && other.box[3] > y2 + 4 && overlapRatio(det.box, other.box) > C.OCCLUDED_OVERLAP_RATIO);
      hidden = occludedByFront;
      if (!isPredicted && !occludedByFront) {
        const last = trajHistory[trajHistory.length - 1];
        // 框的大小跟上一次差太多：多半是這一幀框錯了（兩個人被框成一個、只框到半個人），這個樣本不要。
        // 連續好幾次都這樣才是真的變了（追蹤換了人、從遮擋後走出來）：舊軌跡作廢，從這裡重新開始
        jumpCount = jumped ? (prev ? prev.jumpCount : 0) + 1 : 0;
        if (jumpCount >= C.SCALE_JUMP_CONFIRM) { trajHistory = []; jumpCount = 0; trackRestarted = true; }
        skipSample = jumped && trajHistory.length > 0;
        const sidesNow = truncationSides(det.box, w, h);
        // 只被左或右邊切到：用沒被切的那一邊推回中心（第 10 欄，給與尺度無關的落點用）
        let cutCenter = null, headOut = false, cutHalf = null;
        if (sidesNow.has("left") !== sidesNow.has("right")) {
          const full = trajHistory.filter(p => !p[6] && !p[7] && !p[8]);
          const aspect = full.length ? median(full.map(p => p[4] / p[3])) : C.SI_DEFAULT_ASPECT;
          cutCenter = (sidesNow.has("left") ? x2 - aspect * height / 2 : x1 + aspect * height / 2) - motion.offsetX;
          // 第 11 欄：頭在身體寬度的正中間，看得到的寬度不到全身一半＝頭還在畫面外，框上緣是肩膀（給 LOOMING_ENTRY_TRIM 用）
          headOut = x2 - x1 < aspect * height / 2;
          cutHalf = aspect * height / 2;
        }
        if (!skipSample) trajHistory = trajHistory.concat([[now, footX - motion.offsetX, footY - motion.offsetY, height, x2 - x1,
                                           h / 2 + motion.offsetY - y1, sidesNow.has("left") || sidesNow.has("right"),
                                           sidesNow.has("bottom"), sidesNow.has("top"), cutCenter, headOut, cutHalf]])
          .slice(-C.TRAJECTORY_HISTORY_LEN);
      }
      const win = regressionWindow(trajHistory, now);
      let vx = 0, vy = 0, dhDt = 0;
      if (prev && win.length >= C.TRAJECTORY_MIN_FRAMES && !occludedByFront) {
        const ts = win.map(p => p[0]), hs = win.map(p => p[3]);
        vx = linearSlope(ts, win.map(p => p[1]));
        vy = linearSlope(ts, win.map(p => p[2]));
        const halfPath = w * C.COLLISION_ZONE_RATIO / 2;
        dhDt = loomingDhDt(win, height, truncationSides(det.box, w, h),
          x1 < pathCenterX + halfPath && x2 > pathCenterX - halfPath, h);
        // 這段時間框總共才長大幾個像素：跟框本身的抖動分不出來，不算在靠近。
        // 剛看到的物體只有三四個樣本時最容易這樣，遠處的機車會因此被喊「停」
        const grownPx = dhDt * (ts[ts.length - 1] - ts[0]);
        if (!C.TTC_LOWER_BOUND && dhDt > 0 && grownPx < Math.max(C.LOOMING_MIN_GROWTH_PX * focalScale(), C.LOOMING_MIN_GROWTH_RATIO * height)) dhDt = 0;
        const rawDistanceSpeed = -linearSlope(ts, hs.map(estimatePersonDistanceCm));
        distanceSpeedCmS = (1 - C.DISTANCE_SMOOTH_ALPHA) * prev.distanceSpeedCmS + C.DISTANCE_SMOOTH_ALPHA * rawDistanceSpeed;
        approachState = classifyApproach(distanceSpeedCmS);
      }

      // 碰撞時間預測（TTC）與軌跡外推：分辨「衝著使用者來」與「只是從旁邊經過」
      let [ttc, predictedPoint, inCollisionZone] = predictCollision({
        footX, footY, objectWidth: x2 - x1, frameWidth: w, frameHeight: h, vx, vy, height, dhDt,
        pathRatio: C.COLLISION_ZONE_RATIO, centerX: pathCenterX,
      });
      // 腳底向量：看得到腳的那幾次偵測，把落地點換算到地面，用地面上的相對速度向量找最接近的時刻。
      // 落地點存的是扣掉鏡頭轉動的值：加回現在的累積位移，就是它在「現在這個畫面」裡的位置
      let ground = null, groundHits = 0, groundSince = null, groundCourse = false, passingBy = false, ttcSource = "looming";
      if (C.GROUND_VECTOR_ENABLED && prev && !occludedByFront) {
        // 腳被畫面下緣切掉：框底不是落地點。側邊被切掉：框的中心不是人的中心，露出來的部分變多會被當成橫向移動
        const visible = win.filter(p => !p[7] && !p[6]);
        // 整個身體都看得到、又知道這類物體大概多高：用框高當尺，不必假設手機拿得水平。
        // 同一段軌跡只用一種算法，混著用時兩種算法的落差會被當成速度
        const byHeight = C.CLASS_REAL_HEIGHT_CM[det.rawLabel] != null && visible.every(p => !p[8]);
        const samples = [];
        for (const p of visible) {
          const xPx = p[1] + motion.offsetX - pathCenterX;
          const point = byHeight ? groundPointByHeight(xPx, p[3], det.rawLabel, w, h) : groundPoint(xPx, p[2] - h / 2, w, h);
          if (point && point[1] <= C.GROUND_MAX_RANGE_M) samples.push([p[0], point[0], point[1]]);
        }
        ground = groundApproach(samples, now);
        // 比人寬的物體（汽車）半徑再往外加；已經判定會撞上的，放寬一點才解除，判定才不會在邊緣一閃一閃
        const halfWidthM = (C.CLASS_REAL_HEIGHT_CM[det.rawLabel] ?? 0) / 100 * (x2 - x1) / height / 2;
        const radius = !ground ? 0 : (hitRadiusM(ground.ttc) + Math.max(0, halfWidthM - C.HIT_RADIUS_BODY_M))
          * (prev.groundCourse ? C.HIT_RELEASE_SCALE : 1);
        const courseHit = !!ground && ground.missM <= radius;
        groundCourse = courseHit;
        // 錯身而過：畫面外推用的是固定的像素寬度，8 公尺外的 84 像素等於左右各 1 公尺，
        // 對向走來、只是從旁邊經過的人在遠處全都會被算成「會撞上」。整個框都看得到、又知道這類物體多高時，
        // 腳底向量算得出錯身距離（公尺）：超過半徑就不算會撞上，也不算在路徑上
        passingBy = byHeight && !!ground && Number.isFinite(ground.ttc) && !courseHit
          && !truncationSides(det.box, w, h).size;
        if (passingBy) inCollisionZone = false;
        groundHits = courseHit ? prev.groundHits + (isPredicted ? 0 : 1) : 0;
        groundSince = courseHit ? (prev.groundSince ?? now) : null;
        // 框高那邊已經判定會撞上、而且更早到，就照原來的；否則以腳底向量為準
        if (!C.GROUND_VETO_ONLY && courseHit && groundHits >= C.GROUND_CONFIRM_HITS
            && (prev.ttcSource === "ground" || now - groundSince >= C.GROUND_CONFIRM_SEC)
            && !(inCollisionZone && ttc <= ground.ttc)) {
          const reach = w * C.COLLISION_ZONE_RATIO / 2 + Math.max(1, (x2 - x1) / 2);
          ttc = ground.ttc;
          predictedPoint = [pathCenterX + ground.missX / C.GROUND_HIT_RADIUS_M * reach, h - 1];
          inCollisionZone = true;
          ttcSource = "ground";
        }
      }
      // 議會二：與尺度無關的落點取代畫面像素外推（實驗開關 LANDING_SCALE_INVARIANT）
      const siLanding = C.LANDING_SCALE_INVARIANT && prev && !occludedByFront
        ? scaleInvariantLanding(trajHistory.filter(p => now - p[0] <= Math.max(C.SI_WINDOW_SEC, C.TRAJECTORY_WINDOW_SEC)), motion.offsetX - pathCenterX, det.rawLabel, ttc, prev.siHit) : null;
      if (C.SI_EXIT_VETO && siLanding?.hit && !prev.siHit) {
        const sides = truncationSides(det.box, w, h);
        const side = sides.has("right") && !sides.has("left") ? "right" : sides.has("left") && !sides.has("right") ? "left" : null;
        if (side && exitingFrame(trajHistory, side, now)) siLanding.hit = false;
      }
      // 只被一側切到的殘缺框推回的中心會跳（每秒 4 幀的斜向切入：落點 −0.01 → 0.72 → −0.25 → −0.96 m），
      // 已經判定會撞上、還在靠近、也沒有在走出畫面時，不讓這種單幀結果推翻判定
      if (C.SI_HOLD_WHEN_SIDE_CUT && siLanding && !siLanding.hit && prev.siHit && Number.isFinite(ttc)) {
        const sides = truncationSides(det.box, w, h);
        const side = sides.has("right") && !sides.has("left") ? "right" : sides.has("left") && !sides.has("right") ? "left" : null;
        if (side && !exitingFrame(trajHistory, side, now)) siLanding.hit = true;
      }
      if (siLanding && (ttcSource !== "ground" || (C.SI_VETOES_GROUND && !siLanding.hit))) inCollisionZone = siLanding.hit;
      // 實驗三（消融）ABLATE_LANDING：不看預測落點，只要在靠近（TTC 有限）就算在路徑上
      if (C.ABLATE_LANDING) inCollisionZone = Number.isFinite(ttc);
      const prevTtc = prev ? prev.ttcSec : Infinity;
      const prevHold = prev ? prev.ttcHoldCount : 0;
      // 暫留時不是停在舊值：物體還在靠近，TTC 要跟著時間倒數，「危險」才升得上「停」
      const countdown = Number.isFinite(prevTtc) ? Math.max(0, prevTtc - (now - prev.ttcTime)) : Infinity;
      // 上下都超出畫面：框高已經不會再變大，量到的成長率只是雜訊，不能拿來把 TTC 往後推
      const sidesForTtc = truncationSides(det.box, w, h);
      const clipped = sidesForTtc.has("top") && sidesForTtc.has("bottom");
      const clippedHold = clipped && prev && now - prev.ttcMeasuredAt <= C.TTC_CLIPPED_HOLD_SEC;
      // 腳底向量判定會撞上之後，人走近到腳出了畫面就量不到落地點了，但他還在走過來：照最後的 TTC 繼續倒數。
      // 這時框高那邊算得出 TTC、卻因為畫面上的位置沒動而認為不會撞上，不能讓它把警報取消
      // 框明顯在變小就是對方停下來或走開了，不再倒數
      // 腳在畫面外時 dhDt 只看頭的高低，鏡頭往上抬也會變負：整個框還在變大就不是遠離（149 號：人跨到正前方卻晚 0.6 秒才響）
      const shrinking = dhDt <= -Math.max(C.MIN_DH_DT_FOR_TTC * focalScale(), C.RECEDING_MIN_RATE * height) && smoothSpeed <= 0;
      const groundHold = ttcSource !== "ground" && prev && prev.ttcSource === "ground" && sidesForTtc.has("bottom")
        && !shrinking && now - prev.ttcMeasuredAt <= C.TTC_CLIPPED_HOLD_SEC;
      // GROUND_HOLD_KEEPS_SHORTER：框高說「會撞上但比較晚」也不能取代倒數（實拍 IMG_4571 7.70 秒：0.78 → 2.84，「停」掉回「注意」）
      const measured = Number.isFinite(ttc) && !(clippedHold && ttc > countdown)
        && !(groundHold && (!inCollisionZone || (C.GROUND_HOLD_KEEPS_SHORTER && ttc > countdown)));
      let heldTtc, holdCount;
      // 這一幀真的量得到（真的偵測、沒被擋、框完全沒被畫面切到、完整的框高樣本夠），而且框高說「沒有在靠近」：
      // 暫留的倒數不能繼續。量不到（框被切、從側邊進來、被擋）的情況照舊暫留，那才是暫留要處理的
      // 腳出畫面（只切到下緣）但頭看得到：改用頭頂到地平線的距離當尺度（停在面前的人常常是這樣）
      const onlyBottom = sidesForTtc.size === 1 && sidesForTtc.has("bottom");
      const scaleSamples = !sidesForTtc.size ? win.filter(p => !p[6] && !p[7] && !p[8]).map(p => [p[0], p[3]])
        : onlyBottom ? win.filter(p => !p[6] && !p[8] && p[5] >= C.TOP_SCALE_MIN_PX * focalScale()).map(p => [p[0], p[5]]) : [];
      // 只被左右切到時上下都看得到：框高明顯在縮小就是在遠離（131 號 166.7 秒：救護車開過去越來越遠，還照最初的估計倒數到「停」）
      const sideOnly = sidesForTtc.size > 0 && !sidesForTtc.has("top") && !sidesForTtc.has("bottom");
      const contradicted = C.TTC_HOLD_RELEASE_ON_CONTRADICTION && !isPredicted && !occludedByFront && (sideOnly && shrinking
        || scaleSamples.length >= C.TRAJECTORY_MIN_FRAMES
        && loomingRate(scaleSamples.map(p => p[0]), scaleSamples.map(p => p[1])) < C.TTC_HOLD_CONTRADICT_RATIO / Math.max(countdown, 0.1));
      // 腳底向量的倒數也要看「頭頂停了沒」：走到面前停下的人腳已出畫面，原本照樣倒數到 TTC 0（12-04 實機截圖）
      const stoppedInFront = C.GROUND_HOLD_STOP_RATE > 0 && groundHold && !isPredicted && !occludedByFront
        && scaleSamples.length >= C.TRAJECTORY_MIN_FRAMES
        && loomingRate(scaleSamples.map(p => p[0]), scaleSamples.map(p => p[1])) < C.GROUND_HOLD_STOP_RATE;
      if (measured) [heldTtc, holdCount] = [ttc, 0];
      else if (Number.isFinite(countdown) && ((prevHold < C.TTC_HOLD_FRAMES && !contradicted) || clippedHold || (groundHold && !stoppedInFront))) [heldTtc, holdCount] = [countdown, prevHold + 1];
      else [heldTtc, holdCount] = [Infinity, 0];
      const ttcMeasuredAt = measured ? now : (prev ? prev.ttcMeasuredAt : now);
      // dh/dt 短暫低於門檻時 TTC 暫留，「會不會撞上」也要跟著暫留，否則警報與警示音會一閃一閃
      if (!measured && Number.isFinite(heldTtc)) {
        inCollisionZone = prev.inCollisionZone;
        ttcSource = prev.ttcSource;
        if (groundHold) [ttc, predictedPoint] = [heldTtc, [pathCenterX, h - 1]];
      }
      // 單一幀的抖動不能喊「危險」：要連續一段時間都判定會撞上才算；快撞上了就少等一點，腳已經出畫面（就在面前）完全不等。
      // 用「秒」不用「幾幀」：CPU 手機每秒約 4 幀，數幀數的話同樣設定要多等 3 倍（議會結論）。每秒 10 幀時與原本完全相同
      const zoneOn = Number.isFinite(heldTtc) && heldTtc <= C.TTC_DANGER_SEC && inCollisionZone;
      // 只限剛出現的物體（追蹤不到 ZONE_MIN_SPAN_SEC）：已經追蹤一陣子、真的在靠近的，暫留本來就是在補成長率的短暫低點，照舊算
      const youngTrack = !prev || now - prev.firstSeen < C.ZONE_MIN_SPAN_SEC;
      const newEvidence = !isPredicted && (!C.ZONE_HITS_MEASURED_ONLY || measured || !youngTrack);
      const zoneHits = zoneOn ? (prev ? prev.zoneHits : 0) + (newEvidence ? 1 : 0) : 0;
      const zoneSince = zoneOn ? (prev?.zoneSince ?? (newEvidence ? now : null)) : null;
      const trackedLongEnough = win.length > 1 && win[win.length - 1][0] - win[0][0]
        >= (height >= C.ZONE_NEAR_HEIGHT_RATIO * focalScale() * h ? C.ZONE_MIN_SPAN_NEAR_SEC : C.ZONE_MIN_SPAN_SEC);
      const far = height < C.ZONE_FAR_HEIGHT_RATIO * focalScale() * h;
      const needSec = far ? C.ZONE_CONFIRM_SEC_FAR : heldTtc > C.TTC_URGENT_SEC ? C.ZONE_CONFIRM_SEC : C.ZONE_CONFIRM_SEC_URGENT;
      // 議會二：腳出畫面只代表「很近」，不代表「會撞上」：開了與尺度無關的落點時，要它也判定會撞上才能不等
      const zoneLongEnough = C.ZONE_CONFIRM_OFF || !far && heldTtc <= C.TTC_URGENT_SEC && sidesForTtc.has("bottom")
        && (!C.LANDING_SCALE_INVARIANT || !!siLanding?.hit) ? zoneHits >= 1
        : zoneHits >= C.ZONE_CONFIRM_MIN_HITS && zoneSince != null && now - zoneSince >= needSec - 1e-6;
      if (C.DEBUG_TTC_TRACE) (globalThis.__ttcTrace ??= []).push({
        t: now, id: trackId, box: det.box.map(Math.round), sides: [...sidesForTtc].join("+"), height: Math.round(height),
        win: win.map(p => [+p[0].toFixed(3), Math.round(p[3]), Math.round(p[5]), +p[6], +p[7], +p[8]]),
        dhDt: +dhDt.toFixed(2), ttc: +(+ttc).toFixed(3), heldTtc: +(+heldTtc).toFixed(3), measured, ttcSource,
        countdown: +(+countdown).toFixed(3), groundHold: !!groundHold, groundTtc: ground ? +(+ground.ttc).toFixed(3) : null,
        inZone: inCollisionZone, siHit: !!siLanding?.hit, siX: siLanding ? +siLanding.xAtContactM.toFixed(2) : null, zoneHits, shortcut: !C.ZONE_CONFIRM_OFF && !far && heldTtc <= C.TTC_URGENT_SEC
          && sidesForTtc.has("bottom") && (!C.LANDING_SCALE_INVARIANT || !!siLanding?.hit),
      });
      const zoneConfirmed = inCollisionZone && (trackedLongEnough || (prev && prev.zoneConfirmed))
        && (!(heldTtc <= C.TTC_DANGER_SEC) || zoneLongEnough || (prev && prev.zoneConfirmed && zoneHits > 0));
      const [relativeVx, relativeVy] = relativeVelocity(vx, vy);
      let probability = collisionProbability({
        ttc, predictedX: predictedPoint[0], objectWidth: x2 - x1, frameWidth: w,
        pathRatio: C.COLLISION_ZONE_RATIO, maxTtc: C.TTC_DANGER_SEC, centerX: pathCenterX,
      });

      const occupancyRatio = usedArea / totalPixels;
      const proximityScale = C.PROXIMITY_CLASS_SCALE[det.rawLabel] ?? 1;

      // 多線索距離：深度圖取物體框中央一半區域的逆深度中位數（避開邊緣混到背景）
      let depthM = Infinity, depthTime = prev ? prev.depthTime : -1e9;
      if (disp && groundDisp && depthFresh) {
        depthTime = now;
        const sx = disp.width / w, sy = disp.height / h;
        const qw = (x2 - x1) / 4, qh = (y2 - y1) / 4;
        const cx0 = Math.floor((x1 + qw) * sx), cx1 = Math.max(cx0 + 1, Math.ceil((x2 - qw) * sx));
        const cy0 = Math.floor((y1 + qh) * sy), cy1 = Math.max(cy0 + 1, Math.ceil((y2 - qh) * sy));
        const core = [];
        for (let y = cy0; y < Math.min(cy1, disp.height); y++) {
          for (let x = cx0; x < Math.min(cx1, disp.width); x++) core.push(disp.data[y * disp.width + x]);
        }
        if (core.length) depthM = depthDistanceM(median(core), groundDisp, groundM);
      } else if (prev && now - depthTime <= C.DEPTH_MAX_AGE_SEC) {
        depthM = prev.depthM;
      }
      const [fusedM, occluded, truncated, distanceAgrees] = distanceEstimates(det.rawLabel, det.box, occupancyRatio, det.maskQuality,
        w, h, depthM, proximityScale);
      const levelRatio = effectiveOccupancy(occupancyRatio, fusedM, occluded, truncated, proximityScale);
      const ttcWarningSec = C.TTC_DANGER_SEC * C.TTC_WARNING_MULTIPLIER;

      // 框錯的那一格（只框到半個人、兩人框成一個）公尺數也沿用上一格，和距離分級一致；連續三格都這樣就相信新的
      const shownM = skipSample && Number.isFinite(prev?.shownM) ? prev.shownM : fusedM;

      // TTC 狀態機：預測碰撞時間已降至危險門檻內、且會進入使用者行走路徑才算危險
      const formulaHit = Number.isFinite(ttc) && ttc <= C.TTC_DANGER_SEC && inCollisionZone;
      const warningRaw = (Number.isFinite(ttc) && ttc <= ttcWarningSec && inCollisionZone)
        || occupancyRatio > C.WARNING_OCCUPANCY_RATIO;
      debounceCnt = formulaHit ? C.DEBOUNCE_ON_THRESHOLD : Math.max(0, debounceCnt - 1);
      let state;
      if (formulaHit || debounceCnt >= C.DEBOUNCE_ON_THRESHOLD) state = "RED";
      else if (prevState === "RED" && debounceCnt > 0) state = "RED";
      else if (warningRaw) state = "YELLOW";
      else state = "GREEN";

      // 速度 = 「朝鏡頭靠近」與「橫向穿越行走路徑」兩者取大者
      // 面積變大要有框高成長佐證：人多時面積會因為遮擋、兩人被框成一個而亂跳，遠處的人就被說成「很快」
      const growthPctS = Math.min(smoothSpeed * 100, C.GROWTH_MAX_LOOMING_RATIO * Math.max(dhDt, 0) / height * 100);
      const latRate = lateralRate(relativeVx, footX, w, height, C.COLLISION_ZONE_RATIO, pathCenterX);
      const lateralPct = lateralToSpeedPct(latRate);
      const speedPctS = Math.max(growthPctS, lateralPct);
      // 物體後退時 growth 是負值，不能因此把「沒在動」判成橫越
      const speedSource = lateralPct > Math.max(growthPctS, 0) ? "lateral" : "approach";

      // 距離分級：遮擋或截斷時改用融合距離反推的比例；框貼齊畫面下緣（腳已出畫面）至少偏近
      let proximityLevel = classifyProximity(levelRatio, prev ? prev.proximityLevel : null, proximityScale);
      if (C.TRUNCATED_BOTTOM_MIN_ORANGE && truncated.has("bottom") && proximityLevel === "GREEN"
          && height >= C.TRUNCATED_NEAR_MIN_HEIGHT * focalScale() * h) proximityLevel = "ORANGE";
      if (jumped && prev) proximityLevel = prev.proximityLevel;   // 框錯的那一幀不改距離分級
      const speedLevel = classifyGrowth(speedPctS, prev ? prev.speedLevel : null);
      const trusted = speedTrusted(ground);
      const speedAt = trusted ? now : prev?.speedAt ?? -Infinity;
      const holdSpeed = now - speedAt <= C.SPEED_HOLD_SEC && !speedStale(ground, prev?.speedMs);
      const speedMs = trusted ? Math.hypot(ground.vx, ground.vz) : holdSpeed ? prev?.speedMs ?? null : null;
      // 往哪走和速度是同一次量到的，一起留、一起換
      const heading = trusted ? Math.abs(ground.vx) > Math.abs(ground.vz) ? "cross" : ground.vz > 0 ? "away" : "near" : speedMs == null ? null : prev.heading;
      // 以預測軌跡為主：沿軌跡外推後不在行走路徑上、或正在遠離的物體，距離與速度風險打折
      const receding = shrinking;   // 同一條規則：框明顯在變小 = 對方停下或走開
      // 錯身而過的人也不算在路徑上：兩個人對向走，面積本來就變得很快，不能因此念「很快」
      // 身體已經蓋住正中間、很近、還在變近：現在就擋在面前，不管橫移速度推算他幾秒後會離開（149 號：從側前方走到 1 公尺內都沒響）
      const mid = pathCenterX ?? w / 2, edge = w * 0.05;
      const blocking = proximityLevel === "RED" && approachState === "approaching" && !isPredicted && x1 < mid - edge && x2 > mid + edge;
      const onCourse = !receding && (inCollisionZone || blocking || (!passingBy && trajectoryOnCourse(footX, x2 - x1, w, relativeVx, ttc,
        C.COLLISION_ZONE_RATIO, C.COURSE_HORIZON_SEC, pathCenterX)));
      probability = combinedRiskPct(probability, levelRatio, proximityLevel, speedPctS, speedLevel, proximityScale, onCourse);

      updated.set(trackId, {
        rawLabel: det.rawLabel, label: det.label, box: det.box, realArea: usedArea, smoothSpeed,
        growthRefArea, growthRefTime, debounceCnt, state, time: now, lastSeen, stableArea, stableMask,
        trajHistory, distanceSpeedCmS, mask: displayMask, vx, vy, blurScore: det.blurScore,
        isBlurry: det.isBlurry, elongation: det.elongation, maskQuality: det.maskQuality,
        ttcSec: heldTtc, ttcHoldCount: holdCount, ttcTime: now, ttcMeasuredAt, proximityLevel, speedLevel, speedMs, speedAt, heading, depthM, depthTime, shownM,
        inCollisionZone, maskRejects, groundHits, groundSince, ttcSource, zoneHits, zoneSince, zoneConfirmed, groundCourse, jumpCount, siHit: siLanding ? siLanding.hit : (prev?.siHit ?? false), firstSeen: prev ? prev.firstSeen : now,
      });

      results.push({
        trackId, label: det.label, rawLabel: det.rawLabel, box: det.box, mask: displayMask, state,
        smoothSpeed, occupancyRatio, blurScore: det.blurScore, elongation: det.elongation, motionBlurConfirmed,
        maskReliable, horizontalPosition: horizontalPosition(det.box, w), growthPctS, lateralRate: latRate,
        speedPctS, speedSource, speedLevel, speedMs, heading, ttcSec: heldTtc, predictedPoint, inCollisionZone: zoneConfirmed, onCourse,
        collisionProbability: probability, predictedOffsetPx: predictedPoint[0] - pathCenterX,
        vx, vy, relativeVx, relativeVy, distanceCm: fusedM * 100, distanceSpeedCmS, approachState, proximityLevel,
        badSample: skipSample || hidden, trackRestarted,      // 給混合系統：這一幀的框不可信／追蹤換了人
        isPredicted, ageSec: now - (prev ? prev.firstSeen : now), distanceM: shownM, depthM, distanceAgrees, occluded, truncated: [...truncated].sort(),
        ttcSource, groundVector: ground && { x: ground.x, z: ground.z, vx: ground.vx, vz: ground.vz, speedSe: ground.speedSe, trusted, missM: ground.missM },
      });
    }

    if (C.EXIT_HOLD_KEEPS_HISTORY) {
      for (const [id, state] of this.trackedObjects) if (!updated.has(id)) this.recentStates.set(id, state);
      for (const [id, state] of this.recentStates) if (updated.has(id) || now - state.lastSeen > C.TRACK_LOST_HOLD_SEC) this.recentStates.delete(id);
    }
    this.trackedObjects = updated;
    this.updateCone(frame.imageData.data, current, now, pathCenterX, w, h);
    this.updateStatic(current, now, pathCenterX, disp, depthFresh, w, h);
    // 鏡頭被擋住時不判讀燈號與斑馬線
    this.sceneSpeech = unseeing ? [] : this.scene.update({
      signals: detectionFrame ? this.signals : [], rgba: frame.imageData.data,
      // 前方有地面高低差（連還沒確認的也算）時不判斷斑馬線：實測裡樓梯的踏面看起來就像白色橫條
      crosswalk: C.CROSSWALK_ENABLED && !this.staticState.has("level") && now - this.groundFlatAt <= C.DEPTH_MAX_AGE_SEC, w, h, pathCenterX: pathCenterX ?? w / 2, now,
    });
    // Heard It Come：「會不會撞」改由混合系統決定（行人、車輛）；俯仰角由 app.js 每幀設定，用來定地平線
    const focal = this.measuredFocal = this.motionEstimator.focal?.estimate() ?? null;      // ?.：訊號弱時可能拿到快取裡舊版的 motion.js，量焦距沒有就算了，不能讓偵測停掉
    // 晃動補償（陀螺儀角度 × 焦距）和距離門檻也要一起換：只換碰撞判斷的話，手一晃照樣補錯，模擬裡完全沒有改善。
    // 差 5% 以上才換，不然每幀都在微調
    if (C.AUTO_FOCAL && focal && Math.abs(focal / C.CAMERA_FOCAL_LENGTH_PX - 1) > 0.05) C.CAMERA_FOCAL_LENGTH_PX = focal;
    this.hybrid?.setFocal(C.CAMERA_FOCAL_LENGTH_PX);       // 每次都對齊：settings.json 改了焦距、或辨識當掉重載後，混合判斷原本會停在模型檔的預設值
    if (this.hybrid) this.hybrid.apply(results, now, w, h, C.CAMERA_HEIGHT_CM / 100, this.pitchDeg ?? null, motion);
    for (const r of results) {
      r.collisionProbability = riskFromLevel(r);
      dropStaleSpeed(r, this.trackedObjects.get(r.trackId));
    }
    return results;
  }
}
