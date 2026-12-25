// 在畫面上疊加偵測框、遮罩、標籤、移動方向、碰撞預測與靜態障礙（對應 blindnav/overlay.py）。
import { C } from "./config.js";
import { alertLevelOf, hitSec, isTrackOfInterest, speedDescription } from "./alerts.js";

const MUTED = "#A0A0A0";
const ROAD = "#1E6BFF";            // 預計路線的箭頭

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

const FONT = size => `700 ${size}px system-ui, "PingFang TC", "Microsoft JhengHei", sans-serif`;
// 標籤晶片：有底色的圓角文字，不會超出畫面邊緣
function chip(ctx, text, x, y, bg, fg, size) {
  ctx.font = FONT(size);
  const w = ctx.measureText(text).width + 12, h = size + 8;
  x = Math.max(0, Math.min(x, ctx.canvas.width - w));
  y = Math.max(0, Math.min(y, ctx.canvas.height - h));
  if (bg) {
    ctx.fillStyle = bg;
    roundRect(ctx, x, y, w, h, 5);
    ctx.fill();
  }
  ctx.fillStyle = fg;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + 6, y + h / 2 + 1);
}

// 半透明遮罩：遮罩格子先畫到小畫布，再放大貼到物體位置
// 框每秒要重畫約 30 次：同一個遮罩只上色一次，之後直接貼上（遮罩內容只在每次辨識後才會變）
const maskCache = new WeakMap();
function drawMask(ctx, mask, color, alpha) {
  if (!mask || mask.boxOnly) return;     // 輕量模型沒有輪廓，只畫框
  let cached = maskCache.get(mask.data);
  if (!cached || cached.color !== color || cached.alpha !== alpha) {
    const canvas = cached?.canvas || document.createElement("canvas");
    canvas.width = mask.gw;
    canvas.height = mask.gh;
    const c2 = canvas.getContext("2d");
    const img = c2.createImageData(mask.gw, mask.gh);
    const r = parseInt(color.slice(1, 3), 16), g = parseInt(color.slice(3, 5), 16), b = parseInt(color.slice(5, 7), 16);
    for (let i = 0; i < mask.data.length; i++) {
      if (!mask.data[i]) continue;
      img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255 * alpha;
    }
    c2.putImageData(img, 0, 0);
    cached = { canvas, color, alpha };
    maskCache.set(mask.data, cached);
  }
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(cached.canvas, mask.x, mask.y, mask.gw * mask.cell, mask.gh * mask.cell);
}

// 箭頭的終點：照地面上的速度（公尺）走 1 秒後腳會在畫面哪裡。
// 不用畫面上的像素速度：走路時左右晃動，和人後來真的走的方向差 74 度（程式/arrow_check.py）。量不到就不畫
export function groundArrowEnd(tr) {
  const g = tr.groundVector, [x1, y1, x2, y2] = tr.box, realM = C.CLASS_REAL_HEIGHT_CM[tr.rawLabel] / 100;
  if (!g || !(realM > 0) || !(g.z > 0) || Math.hypot(g.vx, g.vz) < C.GROUND_MIN_SPEED_M_S) return null;
  const z = Math.max(g.z + g.vz, Math.min(0.8, g.z)), k = g.z / z, h = y2 - y1;                   // 已經近到 0.8 公尺內的不能被推遠，箭頭會反過來
  const footX = (x1 + x2) / 2, pxPerM = h / realM;                   // 現在這個距離上，1 公尺是幾像素
  return [footX + ((g.x + g.vx) * k - g.x) * pxPerM, y2 + C.CAMERA_HEIGHT_CM / 100 * pxPerM * (k - 1)];
}

// 量到速度、而且真的在走才畫箭頭。以前沒這個條件：站著的人也有箭頭，指反方向的有 27.5%，加上 roadAgrees 之後 5.3%（程式/arrow_rules.py，全部影片）
export function arrowReady(tr) {
  // 車子的速度含使用者自己在走：比「快」的門檻慢，分不出是車在開還是人走過停著的車
  return tr.ageSec >= C.ARROW_MIN_AGE_SEC && tr.speedMs >= (tr.rawLabel === "person" ? C.GROUND_MIN_SPEED_M_S : C.SPEED_FAST_M_S) && !C.OBSTACLE_CLASSES.includes(tr.rawLabel);
}

// 文字寫「靠近」、AI 路線卻往遠處走（或反過來）：這時兩個都有一半機會是錯的，不畫箭頭
export function roadAgrees(tr, road) {
  const down = road.at(-1)[1] - road[0][1];
  return !(tr.heading === "near" && down < 0 || tr.heading === "away" && down > 0);
}

// 框上的兩行字：是什麼、多遠；多快、多危險、幾秒後會撞上。量不到的就不寫
export function boxText(tr) {
  const title = tr.label + (Number.isFinite(tr.distanceM) ? ` ${tr.distanceM.toFixed(1)} 公尺` : "");
  const info = [], hit = hitSec(tr) != null;
  if (Number.isFinite(tr.speedMs) || C.OBSTACLE_CLASSES.includes(tr.rawLabel) && tr.speedLevel !== "slow") info.push(speedDescription(tr));
  if (hit || tr.proximityLevel !== "GREEN" || info.length) info.push(`風險 ${Math.round(tr.collisionProbability)}%`);
  if (hit) info.push(`約 ${tr.ttcSec.toFixed(1)} 秒後撞上`);
  return [title, info.join(" · ")];
}

// 替一塊文字找不會蓋到別塊的位置：先放框的上面，再往上、往下挪；都放不下回傳 null
export function freeSpot(taken, x, y, bw, bh, w, h) {
  x = Math.max(0, Math.min(x, w - bw));
  for (const dy of [0, -bh, bh, -2 * bh, 2 * bh]) {
    const top = Math.max(0, Math.min(y + dy, h - bh));
    if (taken.every(([a, b, c, d]) => x >= c || x + bw <= a || top >= d || top + bh <= b)) return [x, top];
  }
  return null;
}

// 路線超出畫面的部分切掉，箭頭才會停在畫面裡看得到的地方。[[x, y], …] → 畫面內的那一段（從腳下開始）
export function clipRoad(pts, w, h, pad = 14) {
  const inside = ([x, y]) => x >= pad && x <= w - pad && y <= h - pad;
  const out = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i];
    if (inside(b)) { out.push(b); continue; }
    let lo = 0, hi = 1;                                   // 二分找出離開畫面的那一點
    const at = k => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
    for (let n = 0; n < 12; n++) { const mid = (lo + hi) / 2; if (inside(at(mid))) lo = mid; else hi = mid; }
    out.push(at(lo));
    break;
  }
  return out;
}

// AI 預計路線：沿地面畫出這個人接下來 2 秒會走的路，尖端是要去的方向（白邊讓它在亮、暗地面上都看得到）
function drawRoad(ctx, road, w, h) {
  const pts = clipRoad(road, w, h), tip = pts[pts.length - 1], [x0, y0] = pts[0];
  const len = Math.hypot(tip[0] - x0, tip[1] - y0), head = Math.min(26, len * 0.45);
  if (len < 16) return;                                   // 太短看不出方向，只會像一團東西
  // 尖端的方向看最後一段路，不看最後一個點：點的小抖動不該讓箭頭亂轉
  const from = [...pts].reverse().find(p => Math.hypot(tip[0] - p[0], tip[1] - p[1]) >= head) ?? pts[0];
  const a = Math.atan2(tip[1] - from[1], tip[0] - from[0]);
  const neck = [tip[0] - head * Math.cos(a), tip[1] - head * Math.sin(a)];
  const body = [...pts.slice(0, -1).filter(p => Math.hypot(tip[0] - p[0], tip[1] - p[1]) > head), neck];
  const side = s => [neck[0] + s * head * 0.6 * Math.sin(a), neck[1] - s * head * 0.6 * Math.cos(a)];
  ctx.lineCap = ctx.lineJoin = "round";
  for (const [color, grow] of [["#FFFFFF", 4], [ROAD, 0]]) {
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = Math.min(6, head * 0.35) + grow;
    ctx.beginPath(); ctx.moveTo(...body[0]);
    for (const p of body.slice(1)) ctx.lineTo(...p);
    ctx.stroke();
    ctx.beginPath(); ctx.moveTo(...tip); ctx.lineTo(...side(1)); ctx.lineTo(...side(-1)); ctx.closePath();
    ctx.lineWidth = grow; if (grow) ctx.stroke();
    ctx.fill();
  }
  ctx.lineCap = "butt"; ctx.lineJoin = "miter";
}

// 「使用者行走路徑」：展示時能直接看到碰撞判斷的依據；開啟路徑自適應時跟著平均朝向移動
function drawCollisionZone(ctx, w, h, centerX) {
  const half = w * C.COLLISION_ZONE_RATIO / 2, cx = centerX ?? w / 2;
  ctx.fillStyle = "rgba(255,255,255,.06)";
  ctx.fillRect(cx - half, 0, half * 2, h);
  ctx.setLineDash([8, 8]);
  ctx.strokeStyle = "rgba(220,220,220,.55)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(cx - half, 0); ctx.lineTo(cx - half, h);
  ctx.moveTo(cx + half, 0); ctx.lineTo(cx + half, h);
  ctx.stroke();
  ctx.setLineDash([]);
  chip(ctx, "行走路徑", cx - half + 2, 4, null, MUTED, 13);
}

// 深度圖找到的靜態障礙：紫色斜線框，與 YOLO 物體的綠／橙／紅區分
function drawStaticHazards(ctx, hazards) {
  const c = C.STATIC_HAZARD_COLOR;
  for (const hz of hazards) {
    const [x1, y1, x2, y2] = hz.box;
    ctx.fillStyle = c + "38";
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    ctx.save();
    ctx.beginPath(); ctx.rect(x1, y1, x2 - x1, y2 - y1); ctx.clip();
    ctx.strokeStyle = c; ctx.lineWidth = 1.5; ctx.beginPath();
    for (let d = 0; d < (x2 - x1) + (y2 - y1); d += 22) { ctx.moveTo(x1 + d, y1); ctx.lineTo(x1, y1 + d); }
    ctx.stroke();
    ctx.restore();
    ctx.strokeStyle = c; ctx.lineWidth = 4; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const text = hz.label + (Number.isFinite(hz.distanceM) ? `｜約 ${hz.distanceM.toFixed(1)} 公尺` : "");
    chip(ctx, text, x1, y1 > 30 ? y1 - 28 : y1 + 4, c, "#fff", 17);
  }
}

// 紅綠燈（科展版）：框的顏色就是判讀出的燈號，分不出來時畫灰色
const LIGHT_COLORS = { red: "#E53935", yellow: "#FFD400", green: "#3CC850" };
const LIGHT_TEXT = { red: "紅燈", yellow: "黃燈", green: "綠燈" };
function drawLights(ctx, lights) {
  for (const { box: [x1, y1, x2, y2], color } of lights) {
    const c = LIGHT_COLORS[color] || "#8C8C8C";
    ctx.strokeStyle = c; ctx.lineWidth = 3; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    chip(ctx, LIGHT_TEXT[color] || "號誌", x1, y1 > 26 ? y1 - 24 : y2 + 4, color ? c : null, color === "yellow" ? "#000" : "#fff", 14);
  }
}

// frame：這次分析用的那一幀。畫面與框來自同一幀，手機轉動時框才不會跟畫面錯開
export function drawOverlay(ctx, w, h, allTracks, { pathCenterX = null, staticHazards = [], lights = [], frame = null } = {}) {
  if (ctx.canvas.width !== w || ctx.canvas.height !== h) { ctx.canvas.width = w; ctx.canvas.height = h; }
  ctx.clearRect(0, 0, w, h);
  if (frame) ctx.drawImage(frame, 0, 0, w, h);
  // 這一幀沒有真的看到、只是暫留的物體不畫：畫出來就是沒有東西的地方多一個框
  const tracks = allTracks.filter(tr => !tr.isPredicted);
  drawCollisionZone(ctx, w, h, pathCenterX);
  drawStaticHazards(ctx, staticHazards);
  drawLights(ctx, lights);

  const focus = tracks.filter(isTrackOfInterest);
  // 純背景／靜止物體：只畫細灰框＋類別名稱，不搶視覺焦點
  for (const tr of tracks.filter(t => !isTrackOfInterest(t))) {
    const [x1, y1, x2, y2] = tr.box;
    ctx.strokeStyle = "#8C8C8C"; ctx.lineWidth = 1; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    chip(ctx, tr.label, x1, y1 - 22, null, MUTED, 13);
  }
  for (const tr of focus) drawMask(ctx, tr.mask, C.ALERT_COLORS[alertLevelOf(tr)], 0.35);

  const rank = { STOP: 3, DANGER: 2, NOTICE: 1, SAFE: 0 }, taken = [];
  // 危險的、近的先放字；先畫完全部的框和箭頭，字才不會被別人的框線蓋住
  const order = [...focus].sort((a, b) => rank[alertLevelOf(b)] - rank[alertLevelOf(a)] || b.occupancyRatio - a.occupancyRatio);
  for (const tr of [...order].reverse()) {
    const [x1, y1, x2, y2] = tr.box, level = alertLevelOf(tr);
    ctx.strokeStyle = C.ALERT_COLORS[level];
    ctx.lineWidth = level === "STOP" ? 5 : 3;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (!arrowReady(tr)) continue;
    const road = tr.hybrid?.roadPx;
    if (road?.length > 1 && !roadAgrees(tr, road)) continue;
    const end = !(road?.length > 1) && groundArrowEnd(tr);
    if (road?.length > 1 || end) drawRoad(ctx, end ? [[(x1 + x2) / 2, y2], end] : road, w, h);          // 有 AI 預計路線就用它，沒有就照速度畫直線
  }
  for (const tr of order) {
    const level = alertLevelOf(tr), [x1, y1] = tr.box, [title, info] = boxText(tr);
    const big = level === "SAFE" ? 14 : 17, line = big + 8, bh = line + (info ? 20 : 0);
    ctx.font = FONT(big); const tw = ctx.measureText(title).width + 12;
    ctx.font = FONT(12); const bw = Math.max(tw, info ? ctx.measureText(info).width + 12 : 0);
    const spot = freeSpot(taken, x1, y1 - bh - 2, bw, bh, w, h);
    if (!spot) continue;                                      // 太擠：讓危險的看得清楚，其他只留框
    taken.push([spot[0], spot[1], spot[0] + bw, spot[1] + bh]);
    chip(ctx, title, spot[0], spot[1], C.ALERT_COLORS[level], "#fff", big);
    if (info) chip(ctx, info, spot[0], spot[1] + line, "rgba(20,24,26,.82)", tr.speedMs >= C.SPEED_FAST_M_S ? C.LEVEL_COLORS.ORANGE : "#E8EDEC", 12);
    if (C.DEBUG_PANEL) chip(ctx, `id=${tr.trackId} blur=${Math.round(tr.blurScore)} elong=${tr.elongation.toFixed(1)}`, x1, tr.box[3] + 4, null, "#C8C8C8", 11);
  }
}
