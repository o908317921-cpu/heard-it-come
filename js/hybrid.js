// Heard It Come：數學＋AI 混合碰撞判斷（決策規則 v3.5）。
// 每一幀、每一個人：數學（1/h 回歸 TTC、x/h 落點、CPA、軌跡直線程度 r；腳被切掉時改用頭頂）與
// AI（最近 1 秒的框換成和鏡頭無關的比例＋預計路線 → 梯度提升 → 校準後碰撞機率 p）同時計算，依決策表合併，再經確認才算會撞上。
// 與離線驗證的 Python 程式（AI碰撞模型_市賽/程式/hybrid_system.py、train_final.py）逐行對應；
// tests/hybrid-parity.mjs 用同一批影片的原始框比對兩邊每一幀的結果。
// v3.3「貼邊經過」（sidePass）只在手機端：框貼左右邊時 AI 沒有樣本、原本就退回純數學，Python 端沒有這段，不影響逐幀對答案。
// 模型與決策門檻來自 models/hybrid-model.json（由 程式/export_model.py 產生）。

// ---------- 小工具（與 numpy 相同的定義） ----------
// 只找中間的數（快速選擇），不整個排序：直線擬合每次要取幾百個斜率的中位數，是最花時間的地方。會打亂 v 的順序
function medianOf(v, n) {
  const k = n >> 1;
  let lo = 0, hi = n - 1;
  while (lo < hi) {
    const pivot = v[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (v[i] < pivot) i++;
      while (v[j] > pivot) j--;
      if (i <= j) { const t = v[i]; v[i++] = v[j]; v[j--] = t; }
    }
    if (k <= j) hi = j; else if (k >= i) lo = i; else break;
  }
  if (n % 2) return v[k];
  let below = v[0];                       // 偶數個：左半邊都 ≤ v[k]，取其中最大的
  for (let i = 1; i < k; i++) if (v[i] > below) below = v[i];
  return (below + v[k]) / 2;
}
function median(a) { return medianOf(Float64Array.from(a), a.length); }
// np.interp：xs 遞增；超出範圍取端點值
function interp(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
  const dx = xs[hi] - xs[lo];
  return dx > 0 ? ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / dx : ys[hi];
}
// Theil–Sen：兩兩斜率的中位數；「現在的值」＝各點沿斜率推到最後時刻的中位數。回傳 [現在值, 斜率] 或 null
let slopes = new Float64Array(1024);       // 共用的暫存，不用每次重新配置
export function theilSen(ts, ys) {
  const n = ts.length, last = ts[n - 1];
  if (slopes.length < n * n / 2) slopes = new Float64Array(n * n);
  let m = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    const dt = ts[j] - ts[i];
    if (dt > 0) slopes[m++] = (ys[j] - ys[i]) / dt;
  }
  if (!m) return null;
  const slope = medianOf(slopes, m);
  for (let k = 0; k < n; k++) slopes[k] = ys[k] + slope * (last - ts[k]);
  return [medianOf(slopes, n), slope];
}

// 決策樹加總（不含 sigmoid）：碰撞模型與路線模型共用。所有樹接成連續的陣列，走訪時不用一直換物件
function packTrees(m) {
  const n = m.trees.reduce((a, t) => a + t.f.length, 0);
  const p = { baseline: m.baseline, roots: [], f: new Int16Array(n), t: new Float64Array(n), l: new Int32Array(n), r: new Int32Array(n), v: new Float64Array(n) };
  let base = 0;
  for (const tr of m.trees) {
    p.roots.push(base);
    for (let i = 0; i < tr.f.length; i++) {
      const q = base + i;
      p.f[q] = tr.leaf[i] ? -1 : tr.f[i];               // −1＝葉子
      p.t[q] = tr.t[i]; p.l[q] = base + tr.l[i]; p.r[q] = base + tr.r[i]; p.v[q] = tr.v[i];
    }
    base += tr.f.length;
  }
  return p;
}
function treeSum({ baseline, roots, f, t, l, r, v }, x) {
  let s = baseline;
  for (let i = 0; i < roots.length; i++) {
    let k = roots[i];
    while (f[k] >= 0) k = x[f[k]] <= t[k] ? l[k] : r[k];
    s += v[k];
  }
  return s;
}
// 二次最小平方 y = a + b·x + c·x²，只回傳 c（路線模型用的加速度 ＝ 2c）
function quadratic(xs, ys) {
  const n = xs.length, mx = xs.reduce((a, b) => a + b) / n;
  let s2 = 0, s3 = 0, s4 = 0, t0 = 0, t1 = 0, t2 = 0;
  xs.forEach((x, i) => { const d = x - mx, q = d * d; s2 += q; s3 += q * d; s4 += q * q; t0 += ys[i]; t1 += d * ys[i]; t2 += q * ys[i]; });
  const det = n * (s2 * s4 - s3 * s3) - s2 * s2 * s2;                 // 以平均值為中心：一次項總和為 0
  return det ? (n * (s2 * t2 - s3 * t1) - s2 * s2 * t0) / det : 0;
}

const CLEAR_GATES = new Set(["站著不動", "距離沒變", "正在轉開"]);   // v2.6：明確知道不會撞的理由，連續 0.2 秒就解除
const DANGER_TTC = 2.4;           // 「危險」等級（原系統 TTC_WARN_SEC）；只有 AI 判斷時用 p 對應等級

export class HybridJudge {
  // spec：hybrid-model.json 的內容
  constructor(spec) {
    this.spec = spec;
    this.K = spec.const;
    this.trees = packTrees(spec.model);
    this.roadTrees = spec.path?.models.map(pair => pair.map(packTrees));
    this.hist = new Map();        // 軌跡編號 → [{t, x1, y1, x2, y2, predicted}]
    this.firstSample = new Map(); // 軌跡編號 → 第一次算得出樣本的時間（v2.1「剛出現」）
    this.streak = new Map();      // 軌跡編號 → 連續判定會撞上的時間
    this.clearSince = new Map();  // 軌跡編號 → 從什麼時候起連續「站著不動／正在轉開」（v2.6）
    this.ground = new Map();      // 軌跡編號 → {hz 地平線估計, pts 地面位置}（v3.0 預計路線用；畫面座標都扣掉鏡頭位移）
    this.tops = new Map();        // 軌跡編號 → 全身可見的 [{t, h 框高, y 頭頂}]（v3.2 反推地平線；y 扣掉鏡頭位移）
    this.steadyAt = new Map();    // 軌跡編號 → 最近一次判定「距離沒變」的時間（v2.7）；中間幾幀不能用時沿用
    this.confirmedAt = new Map(); // 軌跡編號 → 最近一次確認會撞上的時間（解除要連續 RELEASE_SEC 不危險）
    this.sideAt = new Map();      // 軌跡編號 → 最近一次被左右緣切到（而且有樣本）的時間（v3.5 走進畫面）
    this.sides = new Map();       // 軌跡編號 → 只貼左或右邊時的 [{t, d 內側邊緣（扣鏡頭位移）, h 框高}]（v3.3 貼邊經過）
  }

  static SIDE_PASS = true;        // v3.3：貼邊經過的判斷（false＝v3.2，比較用）
  static SIDE_PASS_M = 0.6;       // 內側邊緣離行走中線超過這麼遠（公尺）、碰撞前也走不進來，就是從旁經過

  // v3.3 貼邊經過（v3.4 起只剩車輛和補不出來的框會用到）：框只被左或右邊切到、上下都完整時，AI 沒有樣本，原本退回純數學；邊走邊經過路邊停的車，
  // 東西從畫面側邊出去、框越變越大，數學會以為朝我靠近（12/17 雨天實測）。
  // 看得到的內側邊緣離中線多遠÷框高，對不動的東西不隨距離改變（x/h＝X/H），乘上類別身高就是公尺。
  // 內側邊緣在路徑外、而且照最近 1 秒往內移的速度到碰撞時也進不來（往外移不算，保守）→ 從旁經過。
  sidePass(id, cur, W, Hf, H, offX, now, ttc) {
    const K = this.K, E = K.EDGE, L = cur.x1 <= E, R = cur.x2 >= W - E, prev = this.sides.get(id);
    // 追蹤器只是在猜框（沒偵測到）時沿用最近的判斷最多 0.5 秒，不然猜的那幾幀又退回數學
    if (cur.predicted) return !!prev?.beside && now - prev[prev.length - 1].t <= 0.5;
    if (L === R || cur.y1 <= E || cur.y2 >= Hf - E) { this.sides.delete(id); return false; }
    const side = R ? 1 : -1, pts = (this.sides.get(id) ?? []).filter(v => v.t > now - K.WINDOW && Math.sign(v.side) === side);
    pts.push({ t: now, side, d: (R ? cur.x1 : cur.x2) - cur.ox, h: cur.y2 - cur.y1 });
    this.sides.set(id, pts);
    const u = pts.map(v => side * (v.d + offX - W / 2) / v.h), last = u[u.length - 1];
    const fit = pts.length >= 3 && now - pts[0].t >= 0.3 ? theilSen(pts.map(v => v.t), u) : null;
    const inward = fit ? Math.min(fit[1], 0) : 0;
    pts.beside = (last + inward * Math.min(ttc, K.TTC_MAX)) * H > HybridJudge.SIDE_PASS_M;
    return pts.beside;
  }

  static RELEASE_SEC = 0.5;       // 決策規則 v2 第 7 節：連續 0.5 秒不危險才解除，警報才不會一閃一閃

  hitRadius(ttc) {
    const K = this.K, a = Math.min(Math.max((ttc - K.TTC_URGENT) / (K.TTC_MAX - K.TTC_URGENT), 0), 1);
    return K.R_NEAR + (K.R_FAR - K.R_NEAR) * a;
  }

  usable(p, W, Hf, bottomOnly = false) {
    const E = this.K.EDGE;
    return bottomOnly ? p.y2 < Hf - E : !p.predicted && p.y1 > E && p.y2 < Hf - E && p.x1 > E && p.x2 < W - E;
  }
  usableNear(p, W) {              // 腳被切掉可以（改用頭頂），頭頂與左右不行
    const E = this.K.EDGE;
    return !p.predicted && p.y1 > E && p.x1 > E && p.x2 < W - E;
  }

  // v3.2 AI 的輸入（train_final.lens_free）：最近 1 秒在 10 個時間點的 4 種比例共 40 個數字，再加 2 個，和鏡頭視角、畫面比例、俯仰角都無關：
  // 中心橫向÷框高、框高÷現在框高、頭頂移動÷現在框高、寬÷高。腳被切掉時框高由頭頂推：(地平線 − 頭頂)÷k
  lensFree(win, full, tNow, W, hz, k, f, Hf) {
    const K = this.K, ts = win.map(q => q.t), n = K.STEPS, y1 = win.map(q => q.y1);
    const grid = Array.from({ length: n }, (_, i) => tNow - K.WINDOW + K.WINDOW * i / (n - 1));
    const h = full.every(Boolean) ? win.map(q => q.y2 - q.y1) : y1.map(y => Math.max((hz - y) / k, 5));
    const hn = h[h.length - 1], yn = y1[y1.length - 1];
    const cols = [win.map((q, i) => ((q.x1 + q.x2) / 2 - W / 2) / h[i]), h.map(v => v / hn), y1.map(y => (y - yn) / hn), win.map((q, i) => (q.x2 - q.x1) / h[i])];
    // 另外 2 個：多近（現在框高÷焦距）、腳有沒有被切到。只看比例分不出 1 m 和 10 m，突然從很近冒出來的人會來不及警示
    return cols.flatMap(c => grid.map(g => interp(g, ts, c))).concat([hn / f, win[win.length - 1].y2 >= Hf - K.EDGE ? 1 : 0]);
  }

  // 同一個時間窗的橫向 u＝x/h、距離 v＝f/h 與各自的直線擬合（judgeRules 與 straightness 共用，只算一次）
  fit(win, W, f) {
    const t = win.map(q => q.t), h = win.map(q => q.y2 - q.y1), x = win.map(q => (q.x1 + q.x2) / 2 - W / 2);
    const u = x.map((v, i) => v / h[i]), v = h.map(q => f / q);
    return { t, h, x, u, v, fu: theilSen(t, u), fv: theilSen(t, v) };
  }

  // 框完整時：與原演算法相同的 TTC、落點、CPA、偏離角（collision_offline.judge_rules）
  judgeRules(win, W, f, H, fit = this.fit(win, W, f)) {
    const { t, x: xc, fu, fv } = fit, fb = theilSen(t, xc.map(x => Math.atan(x / f)));
    if (!fu || !fv || !fb) return null;
    const [u0, du] = fu, [v0, dv] = fv, db = fb[1];
    if (dv >= 0) return null;
    const ttc = -v0 / dv;
    const sStar = Math.max(0, -(u0 * du + v0 * dv) / (du * du + dv * dv));
    return { ttc, landing: (u0 + du * ttc) * H, cpa: Math.hypot(u0 + du * sStar, v0 + dv * sStar) * H,
             miss: Math.abs(ttc * db), lateral: u0 * H };
  }

  // 腳被切掉時：頭頂在地平線 hz 上方 d = f·gap／Z（train_final.judge_top）。gap：頭頂高出鏡頭幾公尺
  judgeTop(win, W, f, H, hz, gap) {
    if (gap < 0.1) return null;
    const d = win.map(q => hz - q.y1);
    if (d.some(v => v < 5)) return null;
    const t = win.map(q => q.t), Z = d.map(v => f * gap / v);
    const X = win.map((q, i) => ((q.x1 + q.x2) / 2 - W / 2) * Z[i] / f);
    const fz = theilSen(t, Z), fx = theilSen(t, X);
    if (!fz || !fx || fz[1] >= 0) return null;
    const [z0, dz] = fz, [x0, dx] = fx, ttc = z0 / -dz, land = x0 + dx * ttc;
    const sStar = Math.max(0, -(x0 * dx + z0 * dz) / (dx * dx + dz * dz));
    return { ttc, landing: land, cpa: Math.hypot(x0 + dx * sStar, z0 + dz * sStar), miss: Math.abs(land) / z0, lateral: x0 };
  }

  // v3.2 地平線（train_final.horizon）：最近 2 秒有腳被切掉的框時，用最後一次全身可見之前 3 秒的框反推。
  // 全身可見時頭頂 y = 地平線 − k·框高（k 因人而異但固定），所以不用知道身高、鏡頭高度、俯仰角。
  // 反推不出來（框高變化不到 1.3 倍、k 太小）時退回俯仰角推的地平線、身高 1.7 − 鏡頭高。回傳 [hz（現在畫面座標）, gap]
  horizon(id, recentRows, Hf, H, cam, horizonY, offY) {
    const line = recentRows.some(q => !q.fix.full) ? this.ownLine(id) : null;
    return line ? [line[0] + offY, line[1] * H] : [horizonY, H - cam];
  }
  // 這個人自己的框反推 → [地平線（扣掉鏡頭位移）, k＝頭頂高出鏡頭的部分÷身高]；不可靠時 null（train_final.own_line）
  ownLine(id) {
    const K = this.K, tops = this.tops.get(id) ?? [];
    let q = [...tops].sort((a, b) => a.h - b.h || a.y - b.y);
    const n = q.length;
    if (n < 5 || q[n - 1].h < K.OWN_RANGE * q[0].h) return null;
    if (n > K.OWN_MAX) q = Array.from({ length: K.OWN_MAX }, (_, i) => q[i === K.OWN_MAX - 1 ? n - 1 : Math.floor(i * ((n - 1) / (K.OWN_MAX - 1)))]);
    const [end, slope] = theilSen(q.map(v => v.h), q.map(v => v.y));
    return slope <= -K.OWN_MIN_K ? [end - slope * q[q.length - 1].h, -slope] : null;
  }

  // v3.4 行人的框被上緣、左右緣切到時補回完整的框（train_final.repair，驗證數字見那裡）：只用這個人自己以前完整的框，不需要身高。
  // → {x1, y1, x2, y2, full 腳是否算看得到, soft 是否只靠寬度, cut [頭, 側邊]}；補不出來時 null
  repair(id, p, label, W, Hf, H, cam, horizonY) {
    const E = this.K.EDGE, top = p.y1 <= E, feet = p.y2 < Hf - E, left = p.x1 <= E, right = p.x2 >= W - E;
    if (p.predicted || (left && right) || p.x2 <= E || p.x1 >= W - E) return null;
    const cut = [top ? 1 : 0, left || right ? 1 : 0];
    if (!cut[0] && !cut[1]) return { x1: p.x1, y1: p.y1, x2: p.x2, y2: p.y2, full: feet, soft: false, cut };
    if (label !== "person") return null;
    const tops = this.tops.get(id) ?? [], a = tops.length >= 3 ? median(tops.map(v => v.w / v.h)) : this.K.W_RATIO, line = this.ownLine(id);
    const hz = line ? line[0] + p.oy : horizonY, k = line ? line[1] : Math.max(H - cam, 0.1) / H, seen = p.y2 - p.y1, w = p.x2 - p.x1;
    let { x1, y1, x2, y2 } = p, h, soft = false, full = true;
    if (top) {
      if (feet && line && k < 0.85 && p.y2 - hz > 5) h = Math.max((p.y2 - hz) / (1 - k), seen);
      else if (!cut[1]) { h = Math.max(w / a, seen); soft = true; }
      else return null;
      y1 = feet ? p.y2 - h : hz - k * h;
    } else {
      full = feet;
      h = feet ? seen : Math.max((hz - y1) / k, seen);
    }
    if (right) x2 = x1 + Math.max(a * h, w); else if (left) x1 = x2 - Math.max(a * h, w);
    return { x1, y1, x2, y2: full ? y1 + h : y2, full, soft, cut };
  }

  // 最近 sec 秒的 [[現在距離, 變化率], [現在橫向, 變化率]]（train_final.approach）；至少要有一半時間的資料
  approach(win, full, W, f, H, hz, gap, sec, lateral = true) {
    const K = this.K, last = win[win.length - 1].t;
    const idx = win.map((_, i) => i).filter(i => win[i].t > last - sec), q = idx.map(i => win[i]);
    if (q.length < K.MIN_PTS || last - q[0].t < 0.5 * sec) return null;
    let Z;
    if (idx.every(i => full[i])) Z = q.map(p => f * H / (p.y2 - p.y1));
    else {
      const d = q.map(p => hz - p.y1);
      if (gap < 0.1 || Math.min(...d) < 5) return null;
      Z = d.map(v => f * gap / v);
    }
    const t = q.map(p => p.t);
    const fz = theilSen(t, Z);
    if (!lateral) return fz && [fz];                        // 只要距離的變化率，橫向不用算
    const fx = theilSen(t, q.map((p, i) => ((p.x1 + p.x2) / 2 - W / 2) * Z[i] / f));
    return fz && fx ? [fz, fx] : null;
  }

  // 最近的走向（train_final.recent_motion）：[0.5 秒靠近速度, 往外移的落點, 2 秒靠近速度]；算不出來的那一項為 null
  recentMotion(...args) {
    const near = this.approach(...args, this.K.RECENT_SEC), far = this.approach(...args, this.K.STEADY_SEC, false);
    const steady = far ? -far[0][1] : null;
    if (!near) return far ? [null, 0, steady] : null;       // 很近時框常被切到，0.5 秒湊不到 3 幀
    const [[z0, dz], [x0, dx]] = near, land = dz < 0 ? x0 + dx * z0 / -dz : 0;
    // v3.5：要已經從中線往外走才算「往外移」。從旁邊走進來的人，照方向延伸會落在另一邊，但他下一刻就在面前，不是轉開
    return [-dz, land * dx > 0 && x0 * dx > 0 ? Math.abs(land) : 0, steady];
  }
  // v2.7 距離沒變（跟在別人後面走）：2 秒平均幾乎沒靠近（hybrid_system.is_steady）
  isSteady(recent) {
    return recent != null && recent[2] != null && recent[2] < this.K.STILL_MPS;
  }

  // ---------- v3.0 預計路線（predict_path.py、path_fusion.py） ----------
  // 這一幀的框 → 地面位置；頭頂法的地平線由最近 1 秒全身可見的框反推（review_timeline.ground_points）
  addGround(id, p, W, Hf, f, H, cam, horizonY) {
    const E = this.K.EDGE, g = this.ground.get(id) ?? { hz: [], pts: [] };
    this.ground.set(id, g);
    const h = p.y2 - p.y1, xw = (p.x1 + p.x2) / 2 - W / 2 - p.ox;
    let Z;
    if (p.y2 < Hf - E) {
      g.hz.push({ t: p.t, y: p.y1 - p.oy + (H - cam) / H * h });
      Z = f * H / h;
    } else {
      let near = g.hz.filter(q => q.t > p.t - 1);
      if (!near.length) near = g.hz.slice(-5);
      const d = (near.length ? median(near.map(q => q.y)) : horizonY - p.oy) - (p.y1 - p.oy);
      if (d <= 5 || H - cam < 0.1) return false;
      Z = f * (H - cam) / d;
    }
    g.pts.push({ t: p.t, xw, Z });
    while (g.hz.length > 5 && g.hz[0].t < p.t - 2) g.hz.shift();
    while (g.pts[0].t < p.t - 2) g.pts.shift();
    return true;
  }
  // 最近 1 秒的地面位置 → {now, path：0.5、1、1.5、2 秒後的 [橫向, 前方]（公尺）}；資料不足回傳 null
  predictPath(id, t, W, f, offX) {
    const P = this.spec.path, w = (this.ground.get(id)?.pts ?? []).filter(q => q.t > t - 1);
    if (w.length < 5 || w[w.length - 1].t - w[0].t < 0.5) return null;
    const s = w.map(q => q.t - t), X = w.map(q => (q.xw + offX) * q.Z / f), Z = w.map(q => q.Z);
    const [x0, vx] = theilSen(s, X), [z0, vz] = theilSen(s, Z);
    const clip = v => Math.min(Math.max(v, -3), 3), grid = Array.from({ length: P.steps }, (_, i) => -1 + i / (P.steps - 1));
    const rx = X.map((v, i) => v - (x0 + vx * s[i])), rz = Z.map((v, i) => v - (z0 + vz * s[i]));
    const feat = [z0, vx, vz, clip(2 * quadratic(s, X)), clip(2 * quadratic(s, Z)), -s[0],
                  ...grid.map(g => interp(g, s, rx)), ...grid.map(g => interp(g, s, rz))];
    const path = P.horizons.map((h, k) => [x0 + vx * h + treeSum(this.roadTrees[k][0], feat), z0 + vz * h + treeSum(this.roadTrees[k][1], feat)]);
    return { now: [x0, z0], path };
  }
  // 預計路線 → [幾秒後進圈（不會＝4）, 3 秒內最近距離, 那時的橫向距離]；算不出路線時都是 4（path_fusion.path_numbers）
  pathNumbers(road) {
    if (!road) return [4, 4, 4];
    const P = this.spec.path, { now, path } = road, n = path.length, a = path[n - 2], b = path[n - 1];
    const u = [0, ...P.horizons, 3], q = [now, ...path, [b[0] + (b[0] - a[0]) * 2, b[1] + (b[1] - a[1]) * 2]];
    const qx = q.map(v => v[0]), qz = q.map(v => v[1]);
    let enter = 4, best = Infinity, side = 4;
    for (let i = 0; i <= 60; i++) {
      const t = i * 0.05, x = interp(t, u, qx), d = Math.hypot(x, interp(t, u, qz));
      if (d <= P.radius && enter === 4) enter = t;
      if (d < best) { best = d; side = Math.abs(x); }
    }
    return [enter, Math.min(best, 4), Math.min(side, 4)];
  }
  // 預計路線投影到畫面地面上（給疊圖用）：[[x, y], …]，從腳下開始
  pathOnScreen(id, road, W, f, cam, horizonY, offY) {
    const hz = (this.ground.get(id)?.hz ?? []).slice(-15);
    const y0 = hz.length ? median(hz.map(q => q.y)) + offY : horizonY;
    return [road.now, ...road.path].filter(([, Z]) => Z > 0.8).map(([X, Z]) => [W / 2 + f * X / Z, y0 + f * cam / Z]);
  }

  // 軌跡直線程度 r＝殘差穩健標準差 ÷ 正常抖動（v 與 u 取大者）
  straightness(win, W, f, fitted = this.fit(win, W, f)) {
    const K = this.K, { t, h, x, u, v, fu, fv } = fitted;
    const last = t[t.length - 1], hm = median(h), xm = median(x.map(Math.abs));
    let out = 0;
    for (const [series, fit, sig] of [[v, fv, f * K.SIG_H_PX / hm ** 2],
                                 [u, fu, Math.hypot(K.SIG_X_PX / hm, xm * K.SIG_H_PX / hm ** 2)]]) {
      if (!fit) return null;
      const res = series.map((s, i) => s - (fit[0] + fit[1] * (t[i] - last)));
      const mr = median(res);
      out = Math.max(out, 1.4826 * median(res.map(v => Math.abs(v - mr))) / sig);
    }
    return out;
  }

  predict(raw) {
    const s = treeSum(this.trees, raw);
    const c = this.spec.calibrator, p0 = 1 / (1 + Math.exp(-s));
    if (c.type === "platt") {        // Platt 校準：p = 1/(1+exp(−(a·logit(raw)+b)))
      const q = Math.min(Math.max(p0, c.eps), 1 - c.eps);
      return 1 / (1 + Math.exp(-(c.a * Math.log(q / (1 - q)) + c.b)));
    }
    return interp(p0, c.x, c.y);    // 舊版模型檔（保序迴歸）
  }

  // 一幀會不會撞，以及是哪一關決定的（hybrid_system.frame_gate）。mf = [1/TTC, |落點|, CPA, 偏離角, |目前橫向|, 框高比]
  frameDecision(p, mf, r, young, recent = null, side = false) {
    const K = this.K;
    // v2.4：剛出現時只有很近的（突然切入）交給 AI；遠處剛出現的先等數學累積
    if (young) return mf[5] >= K.YOUNG_NEAR_RATIO ? [p >= (young === 2 ? K.P_ENTER : K.P_MID), "剛出現且很近：AI"] : [false, "剛出現：等數學"];
    const ttc = mf[0] > 0 ? 1 / mf[0] : null, L = mf[1];
    const shape = r == null ? "直" : r <= K.R_STRAIGHT ? "直" : r > K.R_CURVED ? "彎" : "略彎";
    // v3.4：人已經被左右緣切到時，錯身的人 TTC 一定很短，而補框後的落點很準，AI 要極有把握才能推翻它
    // v3.5：落點在 E 區（> 1.5 m，正在遠離路徑）也一樣
    const low = side || L > K.ZONE_D ? K.P_HIGH : K.P_LOW;
    if (ttc != null && ttc <= K.SAFETY_TTC && (L <= this.hitRadius(ttc) || p >= low)) return [true, "安全網"];
    // v2.6：安全網之後，最近 0.5 秒的走向可否決落後的 1 秒時間窗
    if (recent) {
      if (recent[0] != null && recent[0] < K.STILL_MPS && (ttc == null || ttc > K.WARN_TTC)) return [false, "站著不動"];
      if (this.isSteady(recent) && (ttc == null || ttc > K.WARN_TTC)) return [false, "距離沒變"];
      if (recent[1] > K.ZONE_C) return [false, "正在轉開"];
    }
    // v2.3：數學算得出軌跡又很直時，「沒在靠近」很可信，AI 要極有把握才推翻
    if (ttc == null) return [p >= (r != null && shape === "直" ? K.P_HIGH : K.P_MID), "數學沒在靠近：AI"];
    if (ttc > K.WARN_TTC) return [p >= K.P_HIGH || (ttc <= K.EARLY_TTC && shape === "彎" && p >= K.P_MID), "還早：AI"];
    if (L <= this.hitRadius(ttc)) return [true, "A/B 區：數學"];
    if (L <= K.ZONE_C) return [p >= low, "C 區：AI"];
    if (L <= K.ZONE_D) return [{ 直: false, 略彎: p >= K.P_MID, 彎: p >= K.P_LOW }[shape], `D 區（${shape}）`];
    return [{ 直: false, 略彎: p >= K.P_HIGH, 彎: p >= K.P_MID }[shape], `E 區（${shape}）`];
  }
  frameHit(p, mf, r, young, recent = null) { return this.frameDecision(p, mf, r, young, recent)[0]; }

  isUrgent(p, mf, young) {
    const K = this.K;
    return (mf[0] > 0 && 1 / mf[0] <= K.URGENT_TTC) || (!!young && mf[5] >= K.YOUNG_NEAR_RATIO && p >= K.P_HIGH);
  }

  // 一條軌跡在這一幀的樣本（train_final.track_samples，答案欄除外）；這一幀不能用時回傳 null。
  // 晃動補償：被切到與否看原始框；計算用的框把「當時以來鏡頭轉了多少」扣回來，換算成現在這個畫面的位置，
  // 手持時鏡頭左右轉動就不會被當成人在橫向移動（腳架、離線訓練資料的位移為 0，結果不變）。
  // 不用行走方向（pathCenterX）平移：會不會撞看的是相對使用者身體的軌跡，與手機朝向無關；平移固定像素反而會算錯落點
  sample(rows, W, Hf, f, H, hz, gap, offNow = [0, 0]) {
    const K = this.K, cur = rows[rows.length - 1];
    if (!cur.fix) return null;                            // v3.4：切到的框用補好的（fix）
    const all = rows.filter(q => q.fix && q.t > cur.t - K.STEADY_SEC), allFull = all.map(q => q.fix.full);
    const allMeas = all.map(q => { const dx = offNow[0] - q.ox, dy = offNow[1] - q.oy, b = q.fix;
        return { ...q, x1: b.x1 + dx, x2: b.x2 + dx, y1: b.y1 + dy, y2: b.y2 + dy }; });
    const p = allMeas[allMeas.length - 1];
    const meas = allMeas.filter(q => q.t > p.t - K.WINDOW), full = allFull.slice(-meas.length);
    const few = meas.length < K.MIN_PTS;                   // 點太少，數學算不了
    let feat, r, hRatio;
    const blur = few || meas.some(q => q.fix.soft);               // 只靠寬度補的：手擺動就會變寬，數學不可靠，交給 AI
    if (blur) {
      feat = r = null;
      hRatio = (full[full.length - 1] ? p.y2 - p.y1 : (hz - p.y1) * H / Math.max(gap, 0.1)) / Hf;
    } else if (full.every(Boolean)) {
      const fitted = this.fit(meas, W, f);
      feat = this.judgeRules(meas, W, f, H, fitted);
      r = this.straightness(meas, W, f, fitted);
      hRatio = (p.y2 - p.y1) / Hf;
    } else {
      feat = this.judgeTop(meas, W, f, H, hz, gap);
      r = null;
      hRatio = gap >= 0.1 ? (hz - p.y1) * H / gap / Hf : 1.0;
    }
    if (few && hRatio < K.YOUNG_NEAR_RATIO) return null;   // v3.5：很近的人第一幀就交給 AI，不等湊滿 3 幀；遠的照舊等
    const mf = feat
      ? [Math.min(Math.max(1 / feat.ttc, 0), 2), Math.min(Math.abs(feat.landing), 3), Math.min(feat.cpa, 3),
         Math.min(feat.miss, 1), Math.min(Math.abs(feat.lateral), 3), hRatio]
      : [0, 3, 3, 1, 3, hRatio];
    let recent = this.recentMotion(allMeas, allFull, W, f, H, hz, gap);
    if (blur && recent) recent = [null, 0, recent[2]];     // 半秒的走向也不可靠，只留 2 秒平均（跟隨）
    const extra = [...cur.fix.cut, meas.filter(q => q.fix.cut[0] || q.fix.cut[1]).length / meas.length];
    return { raw: this.lensFree(meas, full, p.t, W, hz, Math.max(gap, 0.1) / H, f, Hf).concat(extra), mf, r, ttc: feat ? feat.ttc : null, recent };
  }

  // 每一幀呼叫一次。tracks：[{trackId, rawLabel, box:[x1,y1,x2,y2], isPredicted}]；
  // cam：鏡頭離地高度（m）；pitchDeg：鏡頭俯仰角（正＝朝上，null＝當作水平）；
  // motion：偵測器的鏡頭累積位移 {offsetX, offsetY}（像素，陀螺儀＋背景比對；null＝不補償）。
  // 回傳 Map 軌跡編號 → {p, hit, gate, urgent, young, confirmed, ttc}
  update(tracks, now, W, Hf, cam, pitchDeg = null, motion = null) {
    const off = [motion?.offsetX ?? 0, motion?.offsetY ?? 0];
    const K = this.K, f = K.FOCAL_640 * Math.max(W, Hf) / K.MAX_SIDE;
    const horizonY = Hf / 2 + f * Math.tan(((pitchDeg ?? 0) * Math.PI) / 180);   // 鏡頭朝上時地平線在中線下方
    const out = new Map(), seen = new Set();
    for (const tr of tracks) {
      const H = K.HEIGHT_M[tr.rawLabel];
      if (H == null) continue;
      const id = tr.trackId;
      seen.add(id);
      const [x1, y1, x2, y2] = tr.box;
      // 偵測器發現追蹤換了人（框連續突然變大變小）：舊軌跡作廢，當成剛出現的人。
      // 不這樣做，兩人交錯時框黏在一起或編號跳到別人身上，會被算成「以每秒十幾公尺衝過來」
      // v3.5：streak（剛才已判定危險的時間）不清：人從旁邊走進畫面，框也會突然變大；不管是不是同一個人，面前就是有人
      // v3.5：0.6 秒內還被左右緣切到＝這個人正在走進畫面，框突然變大是正常的，不能當成換了人而清掉歷史（IMG_4646：清掉就來不及警示）
      const entering = (this.hist.get(id) ?? []).some(q => q.t > now - K.YOUNG_SEC && (q.x1 <= K.EDGE || q.x2 >= W - K.EDGE));
      if (tr.trackRestarted && !entering) for (const m of [this.hist, this.firstSample, this.clearSince, this.ground, this.tops, this.steadyAt, this.sides]) m.delete(id);
      const rows = (this.hist.get(id) ?? []).filter(q => q.t > now - 2 * K.WINDOW);
      // 上一幀被畫面邊緣切到時，框突然變大是因為整個人走進畫面，不是框錯
      const before = rows[rows.length - 1], bad = !!tr.badSample && !entering && !!before && this.usableNear({ ...before, predicted: false }, W);
      rows.push({ t: now, x1, y1, x2, y2, ox: off[0], oy: off[1], predicted: !!tr.isPredicted || bad });
      this.hist.set(id, rows);
      const cur = rows[rows.length - 1];
      if (this.usable(cur, W, Hf)) {
        const tops = (this.tops.get(id) ?? []).filter(v => v.t > now - K.OWN_SEC);
        tops.push({ t: now, h: cur.y2 - cur.y1, y: cur.y1 - cur.oy, w: cur.x2 - cur.x1 });
        this.tops.set(id, tops);
      }
      cur.fix = this.repair(id, cur, tr.rawLabel, W, Hf, H, cam, horizonY);
      const near2 = rows.filter(q => q.fix && q.t > now - K.STEADY_SEC);
      const [hz, gap] = this.horizon(id, near2, Hf, H, cam, horizonY, off[1]);
      const s = this.sample(rows, W, Hf, f, H, hz, gap, off);
      let road = null;
      if (this.spec.path && tr.rawLabel === "person" && this.usableNear(rows[rows.length - 1], W)
          && this.addGround(id, rows[rows.length - 1], W, Hf, f, H, cam, horizonY)) road = this.predictPath(id, now, W, f, off[0]);
      if (s && this.spec.path) s.raw = s.raw.concat(this.pathNumbers(road));
      let wasConfirmed = this.confirmedAt.has(id) && now - this.confirmedAt.get(id) <= HybridJudge.RELEASE_SEC;
      if (s?.recent?.[2] != null) { if (this.isSteady(s.recent)) this.steadyAt.set(id, now); else this.steadyAt.delete(id); }
      const steady = now - (this.steadyAt.get(id) ?? -Infinity) <= K.STEADY_SEC;
      const beside = this.sidePass(id, cur, W, Hf, H, off[0], now, Number.isFinite(tr.ttcSec) ? tr.ttcSec : K.TTC_MAX);
      if (!s) { out.set(id, { steady, beside, p: null, hit: false, gate: null, urgent: false, young: false, confirmed: wasConfirmed, ttc: null }); continue; }
      // v3.4：「剛出現」從第一次看到完整的框算起（train_final.young_flags）；補的框不能把這段時間提早用掉
      const fs = this.firstSample.get(id) ?? { t: now, whole: false };
      if (!fs.whole && !cur.fix.cut[0] && !cur.fix.cut[1]) { fs.t = now; fs.whole = true; }
      this.firstSample.set(id, fs);
      // v3.5：young＝2 表示正從畫面左右邊走進來，用較低的門檻（hybrid_system.P_ENTER）
      if (cur.fix.cut[1]) this.sideAt.set(id, now);
      const young = now - fs.t < K.YOUNG_SEC ? (now - (this.sideAt.get(id) ?? -9) < K.YOUNG_SEC ? 2 : 1) : 0;
      const p = this.predict(s.raw);
      const [hit, gate] = this.frameDecision(p, s.mf, s.r, young, s.recent, !!cur.fix.cut[1]);
      if (!CLEAR_GATES.has(gate)) this.clearSince.delete(id);
      else if (!this.clearSince.has(id)) this.clearSince.set(id, now);
      if (this.clearSince.has(id) && now - this.clearSince.get(id) >= K.CONFIRM_SEC - 1e-9) {
        this.confirmedAt.delete(id);
        wasConfirmed = false;
      }
      const urgent = this.isUrgent(p, s.mf, young);
      const st = this.streak.get(id) ?? [];
      if (hit) st.push(now); else st.length = 0;
      this.streak.set(id, st);
      const need = urgent ? K.CONFIRM_URGENT : K.CONFIRM_SEC;
      const confirmedNow = hit && st.length >= K.CONFIRM_HITS && st[st.length - 1] - st[0] >= need - 1e-9;
      if (confirmedNow) this.confirmedAt.set(id, now);
      out.set(id, { road, roadPx: road && this.pathOnScreen(id, road, W, f, cam, horizonY, off[1]), steady, p, hit, gate, urgent, young: !!young, confirmed: confirmedNow || wasConfirmed, confirmedNow, ttc: s.ttc, raw: s.raw, mf: s.mf, r: s.r, recent: s.recent });
    }
    for (const id of [...this.hist.keys()]) {          // 太久沒看到的軌跡丟掉
      const rows = this.hist.get(id);
      if (!seen.has(id) && now - rows[rows.length - 1].t > 2 * K.WINDOW) {
        for (const m of [this.hist, this.firstSample, this.streak, this.clearSince, this.ground, this.tops, this.steadyAt, this.confirmedAt, this.sides, this.sideAt]) m.delete(id);
      }
    }
    return out;
  }

  // 把混合判斷套到偵測器的結果上：會不會撞（inCollisionZone）改由混合系統決定；
  // 只有 AI 判斷危險、數學算不出 TTC 時，用 AI 機率決定警示等級（決策規則 v2 第 6.2 節：注意 3.0／危險 2.4／停 1.8 秒）
  apply(results, now, W, Hf, cam, pitchDeg = null, motion = null) {
    const K = this.K, judged = this.update(results, now, W, Hf, cam, pitchDeg, motion);
    for (const r of results) {
      const j = judged.get(r.trackId);
      if (!j) continue;              // 不是行人／車輛：照原本的數學判斷
      r.hybrid = { p: j.p, hit: j.hit, gate: j.gate, confirmed: j.confirmed, steady: j.steady, roadPx: j.roadPx };
      // 這一幀框被左右或上緣切到，混合系統沒有樣本：沿用原本純數學的判斷（它會處理貼邊的框），不能蓋成「不會撞」。
      // 否則斜向走來、一直貼著畫面邊緣的人會漏報。跟隨中（距離沒變）的人除外
      if (j.p == null && !j.confirmed && !j.steady) {
        if (j.beside && HybridJudge.SIDE_PASS) { r.inCollisionZone = false; r.hybrid.gate = "貼邊經過"; }
        continue;
      }
      r.inCollisionZone = j.confirmed;
      if (!j.confirmed) continue;
      // 分級：數學算得出 TTC 就照 TTC（> 3 秒的提早警示最多到「注意」，決策規則 6.1）；算不出來才用 AI 機率（6.2）
      const tier = j.ttc != null ? Math.min(j.ttc, K.TTC_MAX)
        : j.p == null ? K.TTC_MAX : j.p >= K.P_HIGH ? K.URGENT_TTC : j.p >= K.P_MID ? DANGER_TTC : K.TTC_MAX;
      r.ttcSec = Math.min(Number.isFinite(r.ttcSec) ? r.ttcSec : Infinity, tier);
    }
    return results;
  }
}
