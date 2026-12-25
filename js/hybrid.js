// Heard It Come：數學＋AI 混合碰撞判斷（決策規則 v3.13）。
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
    this.sideAt = new Map(); this.cutM = new Map(); this.fillAt = new Map();      // 軌跡編號 → 最近一次被左右緣切到（而且有樣本）的時間（v3.5 走進畫面）
    this.bornAt = new Map(); this.popAt = this.popNow = -Infinity;      // 軌跡編號 → 第一次看到的時間；上一幀有人突然塞到面前的時間（v3.9）
    this.besideAt = new Map();    // 軌跡編號 → 最近一次判定貼邊經過的時間
    this.sides = new Map();       // 軌跡編號 → 只貼左或右邊時的 [{t, d 內側邊緣（扣鏡頭位移）, h 框高}]（v3.3 貼邊經過）
  }

  static STEP_IN = true;          // 橫著踏進來的人不算站著不動（false＝以前，比較用）
  static POP_IN = true;           // v3.9：剛出現就在面前的人不等 AI（false＝v3.8，比較用）
  static POP_Z = 1.5; static POP_X = 0.3;         // 頭頂或身寬估出來 1.5 m 內、身體蓋到中線左右 0.3 m
  static GONE_SEC = 0.5;          // v3.11：這麼久沒看到，就當作走掉了
  static POP_W = 0.5;             // v3.10：身寬（含手臂）約 0.5 m；彎腰、低頭或手機拿歪時頭頂偏低，只看頭頂會估得太遠（0＝v3.9，比較用）
  static WIDTH_Z = 1.7; static WIDTH_AFTER = 1;   // 身寬估出來 1.7 m 內、1 秒內還被左右邊切到
  static BY_WIDTH = true;         // v3.8：頭腳都量不到時，用身寬估距離判斷「走進面前」（false＝v3.7，比較用）
  static REGROWN = true;          // v3.8：走回畫面的人只看完整的框（false＝v3.7，比較用）
  static SIDE_PASS = true;        // v3.3：貼邊經過的判斷（false＝v3.2，比較用）
  static LENGTH_M = { car: 4, motorcycle: 1.6, bicycle: 1.5, bus: 0, truck: 0 };   // v3.7：車長（公尺）。公車、貨車不修正：車越長修正越大，手機偏 10 度時真的會撞到的大車會漏（試過 9 和 5 m）
  static KEEP_OUT = 0.6;          // v3.7：輪子出畫面後，內側邊緣離中線還有當時的六成以上，就當作還在旁邊
  static WALK_MAX = 2.2; static MOVING_LEN = 0.4;      // v3.7：接近速度超過 2.2 m/s 就當車子自己在動；那時車長只算四成
  static SEEN_M = 0.3;            // v3.7：畫面上的內側邊緣直接換算，至少離中線這麼遠才算從旁經過
  static TURN_PX = 0.3;           // v3.7：1 秒內畫面橫移超過三成寬（約 15 度）就當作在轉身；走路左右擺約 1 成
  static BODY_M = 0.35;           // v3.6：車身邊緣離我的中線不到這麼遠（公尺）就會碰到身體
  static FILL_MAX_SEC = 2;        // v3.6：行人塞滿畫面最多警示這麼久
  static FILL_GROW = 1.1;         // v3.6：車輛塞滿畫面時，2 秒內至少變大一成才算在靠近
  static LOW_HEAD = 0.06;         // v3.6：頭頂高出地平線不到畫面高的 6% 就算「比鏡頭矮」
  static SHADOW_BELOW = 0.05;     // v3.7：頭頂低於地平線超過畫面高的 5% 才檢查是不是影子（俯仰角誤差約 1～2 度）
  static LOW_SEC = 1.5;           // v3.6：用最近幾秒的寬度算碰撞時間（寬度比高度抖，所以比 1 秒長）
  static BESIDE_HOLD = 0.25;      // 判定貼邊經過後，這麼久之內單獨一格的「會撞上」不算
  static SIDE_PASS_M = 0.6;       // 內側邊緣離行走中線超過這麼遠（公尺）、碰撞前也走不進來，就是從旁經過

  // v3.3 貼邊經過（v3.4 起只剩車輛和補不出來的框會用到）：框只被左或右邊切到、上下都完整時，AI 沒有樣本，原本退回純數學；邊走邊經過路邊停的車，
  // 東西從畫面側邊出去、框越變越大，數學會以為朝我靠近（12/17 雨天實測）。
  // 看得到的內側邊緣離中線多遠÷框高，對不動的東西不隨距離改變（x/h＝X/H），乘上類別身高就是公尺。
  // 內側邊緣在路徑外、而且照最近 1 秒往內移的速度到碰撞時也進不來（往外移不算，保守）→ 從旁經過。
  // 車頂被切到、車輪還看得到時的車高：車高 ÷（車輪到地平線）對同一輛車是固定的（＝車高 ÷ 鏡頭高），用它自己之前完整的框校正
  vehicleHeight(id, p, H, cam, horizonY) {
    const tops = this.tops.get(id) ?? [], below = p.y2 - horizonY;
    if (below < 10) return null;
    const k = tops.map(v => v.h / (v.y + v.h + p.oy - horizonY)).filter(v => v > 0.5 && v < 5);
    return Math.max((k.length >= 3 ? median(k) : H / cam) * below, p.y2 - p.y1);
  }
  sidePass(id, cur, W, Hf, H, offX, now, ttc, cam, horizonY, len = 0) {
    const K = this.K, E = K.EDGE, L = cur.x1 <= E, R = cur.x2 >= W - E, prev = this.sides.get(id);
    // 追蹤器只是在猜框（沒偵測到）時沿用最近的判斷最多 0.5 秒，不然猜的那幾幀又退回數學
    if (cur.predicted) return !!prev?.beside && now - (prev.kept ?? prev[prev.length - 1].t) <= 0.5;
    const h = cur.y1 > E ? cur.y2 - cur.y1 : this.vehicleHeight(id, cur, H, cam, horizonY);
    // v3.7 輪子出了畫面下緣（約 2.5 m 內）就量不到距離，但車子不會因此跑到面前：沿用最後的判斷，直到車身往中線靠過來。以前直接丟掉，走過路邊停車的最後一兩秒會響
    // 使用者正在轉身：車子可能從旁邊變成正前方，之前的位置都不算數，不能安靜
    const turning = !!prev && Math.abs(offX - (prev.turn = (prev.turn ?? []).concat({ t: now, x: offX }).filter(q => q.t > now - K.WINDOW))[0].x) > HybridJudge.TURN_PX * W;
    if (prev?.beside && !turning && L !== R && cur.y2 >= Hf - E) {
      const side = R ? 1 : -1, edge = side * ((R ? cur.x1 : cur.x2) - cur.ox + offX - W / 2), q = prev[prev.length - 1];
      const was = side * (q.d + offX - W / 2), saw = was + side * (prev.off - offX);      // 換算到現在方向的位置、當時在畫面上的位置：使用者轉身朝車走時，只有後者看得出來
      prev.kept = side === q.side && edge >= HybridJudge.KEEP_OUT * Math.max(was, saw) ? now : prev.kept ?? q.t;
      if (now - prev.kept <= 0.2) return true;
    }
    if (L === R || !h || cur.y2 >= Hf - E) { this.sides.delete(id); return false; }
    const side = R ? 1 : -1, pts = (this.sides.get(id) ?? []).filter(v => v.t > now - K.WINDOW && Math.sign(v.side) === side);
    pts.push({ t: now, side, d: (R ? cur.x1 : cur.x2) - cur.ox, h });
    this.sides.set(id, pts);
    pts.turn = prev?.turn ?? [{ t: now, x: offX }];
    // v3.7 車有長度：畫面上靠中線的那一邊是車子較遠的那一端，直接用近端的高度換算會低估離我多遠（離 0.9 m 的路邊停車會算成 0.3 m）→ 乘上（近端距離＋車長）÷近端距離。已經蓋過中線的不用換
    // 接近得比走路快＝車子自己在動，方向不一定和路平行，換算少一點（寧可多響）
    const f = K.FOCAL_640 * Math.max(W, Hf) / K.MAX_SIDE;
    const grow = pts.length >= 3 && now - pts[0].t >= 0.3 ? theilSen(pts.map(v => v.t), pts.map(v => 1 / v.h)) : null;
    if (grow && -grow[1] * f * H > HybridJudge.WALK_MAX) len *= HybridJudge.MOVING_LEN;
    const seen = pts.map(v => side * (v.d + offX - W / 2) / v.h), u = seen.map((q, i) => q > 0 ? q * (1 + len * pts[i].h / (f * H)) : q);
    const fit = pts.length >= 3 && now - pts[0].t >= 0.3 ? theilSen(pts.map(v => v.t), u) : null, last = fit ? fit[0] : u[u.length - 1];   // v3.7：用擬合後的現在值，框很大時單一幀會差十幾個像素
    const inward = fit ? Math.min(fit[1], 0) : 0;
    // v3.6 車身擋到路：車太寬，離幾公尺就超出畫面側邊，但高度還完整（算得出 TTC），內側邊緣也看得到。
    // 內側邊緣會在我的身體範圍內（半個人寬 0.25 m＋0.1 m）、3 秒內到 → 會撞到車身
    pts.ttc = grow && grow[1] < 0 ? grow[0] / -grow[1] : Infinity;
    pts.blocking = pts.ttc <= K.TTC_MAX && last * H <= HybridJudge.BODY_M;
    // 完全安靜的條件比較嚴：沒換算車長的距離也要夠遠。手機沒對準前進方向時，換算會把偏差一起放大，正前方的車會被當成在旁邊
    pts.off = offX;
    pts.beside = !turning && (last + inward * Math.min(ttc, K.TTC_MAX)) * H > HybridJudge.SIDE_PASS_M && (fit ? theilSen(pts.map(v => v.t), seen)[0] : seen[seen.length - 1]) * H > HybridJudge.SEEN_M;
    return pts.beside;
  }

  static RELEASE_SEC = 0.5;       // 決策規則 v2 第 7 節：連續 0.5 秒不危險才解除，警報才不會一閃一閃

  // 用量到的焦距（長邊 640 畫面的像素）取代預設值。複製一份常數，不改到共用的模型檔
  setFocal(f640) { if (f640 !== this.K.FOCAL_640) this.K = { ...this.K, FOCAL_640: f640 }; }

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
    if (label !== "person") {                             // v3.6 車頂超出畫面（公車、卡車靠近時）：由車輪的位置推回車高；側邊被切的交給 sidePass
      const h = top && feet && !cut[1] ? this.vehicleHeight(id, p, H, cam, horizonY) : null;
      return h ? { x1: p.x1, y1: p.y2 - h, x2: p.x2, y2: p.y2, full: true, soft: false, cut } : null;
    }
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

  // v3.6 塞滿畫面：頭、腳、側邊同時被切到，補不出完整的框，AI 和數學都沒有樣本，但人就在面前。
  // 看得到的內側邊緣已經到中線附近（錯身的人這時內側邊緣還在很外面）→ 擋在正前方
  fillsFrame(rows, W, Hf) {
    const J = this.K, E = J.EDGE, cur = rows[rows.length - 1], R = cur.x2 >= W - E, L = cur.x1 <= E;
    if (cur.predicted || cur.y1 > 2 * E || cur.y2 < Hf - 2 * E - 1 || !(L || R)) return false;
    if (L && R) return true;
    const inner = q => ((R ? q.x1 : q.x2) - W / 2) * (R ? 1 : -1) / W, c = inner(cur);      // 正＝還沒到中線
    const old = rows.find(q => !q.predicted && q.t > cur.t - 0.45 && q.t < cur.t - 0.1 && (R ? q.x2 >= W - E : q.x1 <= E));
    const v = old ? (c - inner(old)) / (cur.t - old.t) : 0;
    return c <= J.FILL_X || v < 0 && c + v * J.FILL_SEC <= 0;
  }
  // v3.10 前面的人走著走著，另一個人從旁邊切進來，追蹤會把舊編號給新的人（12-18 實拍 IMG_5728）：前後兩幀的框重疊不到一半。
  // 這時前一個人留下的「距離沒變」不能算在新的人身上，不然他塞滿畫面也會安靜 2 秒
  swapped(rows, now) {
    const area = q => (q.x2 - q.x1) * (q.y2 - q.y1);
    return rows.some((q, i) => {
      const p = rows[i - 1];
      if (!p || q.predicted || q.t <= now - this.K.STEADY_SEC) return false;
      const both = Math.max(Math.min(q.x2, p.x2) - Math.max(q.x1, p.x1), 0) * Math.max(Math.min(q.y2, p.y2) - Math.max(q.y1, p.y1), 0);
      return both < 0.5 * (area(q) + area(p) - both);
    });
  }
  // v3.6 車輛塞滿畫面：輪子已經在畫面下緣外（約 2.5 m 內）、車身蓋過中線，而且最近 2 秒真的變大
  //（站在停著的車旁邊不算；輪子還看得到的也不算，不然在路口等，公車從前面橫越過去也會響）
  vehicleFills(rows, W, Hf) {
    const E = this.K.EDGE, cur = rows[rows.length - 1], L = cur.x1 <= E, R = cur.x2 >= W - E;
    if (cur.predicted || cur.y2 < Hf - E || !(L || R)) return false;
    if (!(L && R) && !(((R ? cur.x1 : cur.x2) - W / 2) * (R ? 1 : -1) / W <= this.K.FILL_X)) return false;
    // 前後各取一段的中位數再比：框很大時單一幀的抖動就超過一成，站在車旁邊會被當成一直在變大
    const win = rows.filter(q => !q.predicted && q.t > cur.t - this.K.STEADY_SEC), late = win.filter(q => q.t > cur.t - 0.4), early = win.filter(q => q.t < win[0].t + 0.4 && q.t < cur.t - 0.4);
    if (!early.length) return false;
    const grew = size => median(late.map(size)) / median(early.map(size)) >= HybridJudge.FILL_GROW;
    return grew(q => q.x2 - q.x1) || grew(q => q.y2 - q.y1);
  }
  // v3.6 比鏡頭矮的人（小孩、坐輪椅）走近、腳超出畫面：頭頂在地平線附近或以下，judgeTop 算不出距離，會變成「沒在靠近」。
  // 改用身體寬度：寬度和距離成反比，1/寬 的直線擬合就是碰撞時間，不需要身高。回傳 TTC（秒），不符合時 null
  lowAhead(rows, W, Hf, horizonY, offNow) {
    const K = this.K, E = K.EDGE, cur = rows[rows.length - 1];
    if (cur.predicted || cur.y2 < Hf - E || cur.y1 <= E || horizonY - cur.y1 >= HybridJudge.LOW_HEAD * Hf) return null;
    const win = rows.filter(q => !q.predicted && q.t > cur.t - HybridJudge.LOW_SEC && q.x1 > E && q.x2 < W - E);
    if (win.length < 4 || cur.t - win[0].t < 0.6) return null;
    const t = win.map(q => q.t), v = theilSen(t, win.map(q => 1 / (q.x2 - q.x1)));
    if (!v || v[1] >= 0 || v[0] <= 0) return null;
    // 使用者自己的影子（v3.7）：光從背後來，越走影子越長，頭往上移；比鏡頭矮的人靠近時頭只會往下移。頭明顯在地平線下、卻一邊變寬一邊往上移 → 不是人
    if (cur.y1 - horizonY > HybridJudge.SHADOW_BELOW * Hf && theilSen(t, win.map(q => q.y1 - q.oy))[1] < 0) return null;
    const ttc = v[0] / -v[1], u = theilSen(t, win.map(q => ((q.x1 + q.x2) / 2 + offNow[0] - q.ox - W / 2) / (q.x2 - q.x1)));
    const wide = K.W_RATIO * K.HEIGHT_M.person;                // 身寬約幾公尺
    return ttc <= K.WARN_TTC && Math.abs(u[0]) * wide <= K.R_FAR && Math.abs(u[0] + u[1] * ttc) * wide <= K.ZONE_C ? ttc : null;
  }
  // v3.8 只露半個身子的人整個走回畫面時，框會一下變高很多，1 秒的時間窗會以為他衝過來（跟在同學後面走，IMG_5905）。
  // 只用身體完整的那幾幀重算：沒有變近，或到面前還超過 WARN_TTC → true。完整的幀不夠 0.2 秒、或是剛出現的人不判斷，照原本的警示
  regrown(rows) {
    const K = this.K, cur = rows[rows.length - 1], win = rows.filter(q => q.fix && q.t > cur.t - K.WINDOW);
    if (!cur.fix || cur.fix.cut[1] || !win.some(q => q.fix.cut[1])) return false;
    const w = win.filter(q => !q.fix.cut[0] && !q.fix.cut[1] && q.fix.full);
    if (w.length < K.MIN_PTS || cur.t - w[0].t < 0.2 - 1e-9) return false;
    const v = theilSen(w.map(q => q.t), w.map(q => 1 / (q.y2 - q.y1)));
    return !!v && (v[1] >= 0 || v[0] / -v[1] > K.WARN_TTC);
  }
  // v3.8 剛從畫面左右邊走進來、頭腳都被切掉的人：walkingIn 量不到距離就放棄。左右兩邊都看得到時，身體看起來越寬就越近，
  // 改用身寬估距離，條件用 walkingIn 的 ENTER_*，已經走到正中間的也算。側身走過去的人看起來比較窄，會估得比實際遠，不容易誤報
  enteringByWidth(id, rows, W, Hf, f, offX) {
    const J = this.K, now = rows[rows.length - 1].t;
    if (now - (this.sideAt.get(id) ?? -Infinity) > HybridJudge.WIDTH_AFTER) return false;
    const k = rows.filter(q => !q.predicted && q.t > now - this.span(J.ENTER_WIN, 2) && q.x1 > J.EDGE && q.x2 < W - 1 - J.EDGE && q.y2 >= Hf - 1 - J.EDGE);
    if (k.length < 3 || k[k.length - 1].t !== now || now - k[0].t < 0.12) return false;
    const Z = k.map(q => J.W_RATIO * J.HEIGHT_M.person * f / (q.x2 - q.x1)), X = k.map((q, i) => ((q.x1 + q.x2) / 2 + offX - q.ox - W / 2) * Z[i] / f);
    const t = k.map(q => q.t), [x0, vx] = theilSen(t, X), [z0] = theilSen(t, Z), x1 = x0 + vx * J.ENTER_SEC;
    return z0 <= HybridJudge.WIDTH_Z && Math.abs(vx) >= J.ENTER_V && (Math.abs(x0) <= J.ENTER_X || x0 * vx < 0 && (Math.abs(x1) <= J.ENTER_X || x0 * x1 < 0));
  }
  // v3.9 突然塞到面前（12-22 實拍 11 支）：第一次看到就在約 1 m 內、擋在身前的人。碰撞 AI 沒看過這種畫面，只給兩到五成，這麼近也不必等它。
  // 人走太快時每幀都換編號，所以「連續兩幀」不分編號一起算
  popsIn(id, rows, now, W, Hf, f, cam, horizonY) {
    const E = this.K.EDGE, cur = rows[rows.length - 1];
    if (cur.predicted || now - this.bornAt.get(id) >= this.K.YOUNG_SEC || cur.y2 < Hf - 2 * E - 1) return false;
    const byHead = f * (this.K.HEIGHT_M.person - cam) / Math.max(horizonY - cur.y1, 1), shadow = cur.y1 - horizonY > HybridJudge.SHADOW_BELOW * Hf;      // 頭頂比地平線低很多＝自己的影子（IMG_5750），不用身寬估
    const byWidth = HybridJudge.POP_W && !shadow ? f * HybridJudge.POP_W / (cur.x2 - cur.x1) : Infinity;
    const Z = cur.y1 <= 2 * E ? 0.7 : Math.min(byHead, byWidth), side = x => (x - W / 2) * Z / f;
    if (Z > HybridJudge.POP_Z || side(cur.x1) > HybridJudge.POP_X || side(cur.x2) < -HybridJudge.POP_X) return false;
    this.popNow = now;
    return now - this.popAt <= this.span(0.25, 1);
  }
  // 「連續 n＋1 格」要在多少秒內：慢的手機每秒只有 3 格，寫死秒數就永遠湊不滿，規則等於沒開。一格最多當 0.4 秒，再慢就不算連續
  span(sec, n) { return Math.max(sec, 1.1 * n * Math.min(this.gapSec ?? 0, 0.4)); }
  // v3.12 多久沒看到才算走掉：已經在前面 2.5 秒以上的人（跟著他走）被擋住一下再出現，還是同一個人，不是突然冒出來
  goneSec(id, q) { return q.t - this.bornAt.get(id) >= 2.5 ? 2 : HybridJudge.GONE_SEC; }
  // 第一次看到這個人的時間；剛剛差不多位置已經有人（追蹤換編號）就沿用他的
  born(id, cur, now) {
    let t = now;
    for (const [other, rows] of this.hist) {
      if (other === id || !this.bornAt.has(other)) continue;
      const q = rows.findLast(v => !v.predicted);
      if (!q || now - q.t > this.goneSec(other, q)) continue;      // v3.11：早就走掉的人不算（IMG_5937：連續有人冒出來時，第二個人被當成一直都在）
      const w = Math.min(cur.x2, q.x2) - Math.max(cur.x1, q.x1), h = Math.min(cur.y2, q.y2) - Math.max(cur.y1, q.y1);
      const area = v => (v.x2 - v.x1) * (v.y2 - v.y1), both = Math.max(w, 0) * Math.max(h, 0);
      if (both > 0.3 * (area(cur) + area(q) - both)) t = Math.min(t, this.bornAt.get(other));
    }
    return t;
  }
  // 連續判定會撞多久才算數（緊急時較短）；回傳這一幀是否確認
  confirm(id, now, hit, urgent) {
    const K = this.K, st = this.streak.get(id) ?? [];
    if (hit) st.push(now); else st.length = 0;
    this.streak.set(id, st);
    const ok = hit && st.length >= K.CONFIRM_HITS && now - st[0] >= (urgent ? K.CONFIRM_URGENT : K.CONFIRM_SEC) - 1e-9;
    if (ok) this.confirmedAt.set(id, now);
    return ok;
  }

  // v3.6 走進面前（只用補好的框與地平線，不用 AI；與 train_final.walking_in 相同）。TTC 只看距離有沒有縮短，橫著走進來的人距離幾乎不變，
  // 數學會說「沒在靠近」；改用最近的地面位置推算 ENTER_SEC 秒後他在不在我正前方。原本就在正前方的人（跟隨）沒有從旁邊進來，不會觸發。
  // q：晃動補償後的框；full：每幀腳是否看得到
  walkingIn(q, full, W, f, H, hz, gap) {
    const J = this.K, last = q[q.length - 1].t, k = q.map((_, i) => i).filter(i => q[i].t > last - this.span(J.ENTER_WIN, 2));
    if (k.length < 3 || last - q[k[0]].t < 0.12) return false;
    const Z = k.map(i => full[i] ? f * H / (q[i].y2 - q[i].y1) : gap >= 0.1 && hz - q[i].y1 >= 5 ? f * gap / (hz - q[i].y1) : NaN);
    if (Z.some(v => !(v > 0))) return false;
    const t = k.map(i => q[i].t), X = k.map((i, j) => ((q[i].x1 + q[i].x2) / 2 - W / 2) * Z[j] / f);
    const [x0, vx] = theilSen(t, X), [z0, vz] = theilSen(t, Z), x1 = x0 + vx * J.ENTER_SEC, z1 = z0 + Math.max(Math.min(vz, 0), -2) * J.ENTER_SEC;
    const wide = X.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    return wide > J.ENTER_X && x0 * vx < 0 && Math.abs(vx) >= J.ENTER_V && (Math.abs(x1) <= J.ENTER_X || x0 * x1 < 0) && z1 <= J.ENTER_Z;
  }

  // 最近的走向（train_final.recent_motion）：[0.5 秒靠近速度, 往外移的落點, 2 秒靠近速度]；算不出來的那一項為 null
  recentMotion(...args) {
    const near = this.approach(...args, this.K.RECENT_SEC), far = this.approach(...args, this.K.STEADY_SEC, false);
    const steady = far ? -far[0][1] : null;
    if (!near) return far ? [null, 0, steady] : null;       // 很近時框常被切到，0.5 秒湊不到 3 幀
    const [[z0, dz], [x0, dx]] = near, land = dz < 0 ? x0 + dx * z0 / -dz : 0;
    // 從旁邊橫著踏進我的路：前後距離幾乎不變，不能當成「站著不動／距離沒變」（142 號 3.5 秒：1.7 公尺的人切進來，警報卻停了 0.8 秒）
    // 人的前後速度算出每秒 4 公尺以上，是頭被畫面左右邊切掉、把肩膀當頭頂（同一處算成 8 公尺外、每秒退 18 公尺）：當作不知道
    if (HybridJudge.STEP_IN && args[4] === this.K.HEIGHT_M.person && Math.abs(dz) > 4) return [null, 0, null];
    if (HybridJudge.STEP_IN && x0 * dx < 0 && Math.abs(dx) >= this.K.ENTER_V && Math.abs(x0) > this.K.ENTER_X) return [null, 0, null];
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
    let Z, far = Infinity;
    if (p.y2 < Hf - E) {
      g.hz.push({ t: p.t, y: p.y1 - p.oy + (H - cam) / H * h });
      Z = f * H / h;
    } else {
      let near = g.hz.filter(q => q.t > p.t - 1);
      if (!near.length) near = g.hz.slice(-5);
      const hz = near.length ? median(near.map(q => q.y)) : horizonY - p.oy, d = hz - (p.y1 - p.oy);
      far = f * cam / Math.max(Hf - p.oy - hz, 1);            // 畫面下緣那塊地多遠：腳在它下面，人不可能比它更遠
      if (d <= 5 || H - cam < 0.1) return false;
      Z = f * (H - cam) / d;
    }
    g.pts.push({ t: p.t, xw, Z, far, cut: p.y2 >= Hf - E });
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
  pathOnScreen(id, road, W, f, cam, horizonY, offY, footY = null) {
    const hz = (this.ground.get(id)?.hz ?? []).slice(-15);
    // 腳看得到就用這一格的腳對齊：平均的地平線在手機剛晃過時會差很多，箭頭會從小腿或腳前面冒出來
    const y0 = footY != null ? footY - f * cam / road.now[1] : hz.length ? median(hz.map(q => q.y)) + offY : horizonY;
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
    const [hit, gate] = this.decisionTable(p, mf, r, young, recent, side);
    return !hit && recent?.[3] ? [true, "走進面前"] : [hit, gate];
  }
  decisionTable(p, mf, r, young, recent, side) {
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
  // 車子衝過來：每秒 5 公尺以上（走路不可能這麼快，一定是車在動）、1.5 秒內到、現在和到的時候都在身邊約 1 公尺內。
  // 這種車從看到到擦身只有 1 秒多，等「剛出現」的資料累積夠就過去了（129 號）。連續兩格才算，由 confirm 把關
  rushing(label, mf, Z) {
    return label !== "person" && mf[0] >= 1 / 1.5 && Z * mf[0] >= 5 && mf[1] <= 1 && mf[4] <= 1.2;
  }
  frameHit(p, mf, r, young, recent = null) { return this.frameDecision(p, mf, r, young, recent)[0]; }

  isUrgent(p, mf, young, recent = null) {
    const K = this.K;
    return !!recent?.[3] || (mf[0] > 0 && 1 / mf[0] <= K.URGENT_TTC) || (!!young && mf[5] >= K.YOUNG_NEAR_RATIO && p >= K.P_HIGH);
  }

  // 一條軌跡在這一幀的樣本（train_final.track_samples，答案欄除外）；這一幀不能用時回傳 null。
  // 晃動補償：被切到與否看原始框；計算用的框把「當時以來鏡頭轉了多少」扣回來，換算成現在這個畫面的位置，
  // 手持時鏡頭左右轉動就不會被當成人在橫向移動（腳架、離線訓練資料的位移為 0，結果不變）。
  // 不用行走方向（pathCenterX）平移：會不會撞看的是相對使用者身體的軌跡，與手機朝向無關；平移固定像素反而會算錯落點
  sample(rows, W, Hf, f, H, hz, gap, offNow = [0, 0], label = "person") {
    const person = label === "person", wide = this.K.EXTRA_W?.[label] ?? 0;      // v3.6 車身比人寬的部分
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
      ? [Math.min(Math.max(1 / feat.ttc, 0), 2), Math.min(Math.max(Math.abs(feat.landing) - wide, 0), 3), Math.min(feat.cpa, 3),
         Math.min(feat.miss, 1), Math.min(Math.abs(feat.lateral), 3), hRatio]
      : [0, 3, 3, 1, 3, hRatio];
    let recent = this.recentMotion(allMeas, allFull, W, f, H, hz, gap);
    if (blur && recent) recent = [null, 0, recent[2]];     // 半秒的走向也不可靠，只留 2 秒平均（跟隨）
    // 最後一項（v3.6）：是否正走進面前
    if (recent) recent = [recent[0], Math.max(recent[1] - wide, 0), recent[2]];
    recent = [...(recent ?? [null, 0, null]), person && this.walkingIn(allMeas, allFull, W, f, H, hz, gap)];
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
    this.popAt = this.popNow;
    this.gapSec = now - (this.lastT ?? now); this.lastT = now;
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
      // v3.11 同一個編號隔很久才又出現：可能是另一個人（IMG_5940），重新算第一次看到的時間，之前的「距離沒變」也不算
      const last = tr.rawLabel === "person" && !cur.predicted ? rows.findLast(q => q !== cur && !q.predicted) : null;
      if (last && now - last.t > this.goneSec(id, last)) { this.bornAt.delete(id); this.steadyAt.delete(id); }
      if (tr.rawLabel === "person" && !this.bornAt.has(id)) this.bornAt.set(id, this.born(id, cur, now));
      const pop = HybridJudge.POP_IN && tr.rawLabel === "person" && this.popsIn(id, rows, now, W, Hf, f, cam, horizonY);
      if (pop && !(this.streak.get(id)?.[0] <= now - K.CONFIRM_URGENT)) this.streak.set(id, [now - K.CONFIRM_URGENT]);     // 上一幀已經確認過一次
      if (this.usable(cur, W, Hf)) {
        const tops = (this.tops.get(id) ?? []).filter(v => v.t > now - K.OWN_SEC);
        tops.push({ t: now, h: cur.y2 - cur.y1, y: cur.y1 - cur.oy, w: cur.x2 - cur.x1 });
        this.tops.set(id, tops);
      }
      cur.fix = this.repair(id, cur, tr.rawLabel, W, Hf, H, cam, horizonY);
      const near2 = rows.filter(q => q.fix && q.t > now - K.STEADY_SEC);
      const [hz, gap] = this.horizon(id, near2, Hf, H, cam, horizonY, off[1]);
      const s = this.sample(rows, W, Hf, f, H, hz, gap, off, tr.rawLabel);
      let road = null;
      if (this.spec.path && tr.rawLabel === "person" && this.usableNear(rows[rows.length - 1], W)
          && this.addGround(id, rows[rows.length - 1], W, Hf, f, H, cam, horizonY)) road = this.predictPath(id, now, W, f, off[0]);
      if (s && this.spec.path) s.raw = s.raw.concat(this.pathNumbers(road));
      let wasConfirmed = this.confirmedAt.has(id) && now - this.confirmedAt.get(id) <= HybridJudge.RELEASE_SEC;
      if (s?.recent?.[2] != null) { if (this.isSteady(s.recent)) this.steadyAt.set(id, now); else this.steadyAt.delete(id); }
      const steady = now - (this.steadyAt.get(id) ?? -Infinity) <= K.STEADY_SEC;
      const beside = this.sidePass(id, cur, W, Hf, H, off[0], now, Number.isFinite(tr.ttcSec) ? tr.ttcSec : K.TTC_MAX, cam, horizonY, HybridJudge.LENGTH_M[tr.rawLabel]);
      const fills = !s && (!steady || this.swapped(rows, now)) && tr.rawLabel === "person" && this.fillsFrame(rows, W, Hf);   // 跟在別人後面（距離沒變）不算
      const fill = this.fillAt.get(id);
      if (fills) this.fillAt.set(id, { since: fill && now - fill.last <= HybridJudge.FILL_MAX_SEC ? fill.since : now, last: now });
      if (fills && now - this.fillAt.get(id).since <= HybridJudge.FILL_MAX_SEC) {                // 這麼近還沒撞上，就是停下來了（面對面講話）
        const now2 = this.confirm(id, now, true, true);
        out.set(id, { steady, beside: false, p: null, hit: true, gate: "塞滿畫面", urgent: true, young: false, confirmed: now2 || wasConfirmed, confirmedNow: now2, ttc: null });
        continue;
      }
      if (!s && !beside && tr.rawLabel !== "person" && this.vehicleFills(rows, W, Hf)) {
        const ok = this.confirm(id, now, true, true);
        out.set(id, { steady, beside: false, p: null, hit: true, gate: "塞滿畫面", urgent: true, young: false, confirmed: ok || wasConfirmed, confirmedNow: ok, ttc: null });
        continue;
      }
      const edge = this.sides.get(id);
      if (!s && tr.rawLabel !== "person" && !cur.predicted && edge?.blocking) {
        const ok = this.confirm(id, now, true, edge.ttc <= K.URGENT_TTC);
        out.set(id, { steady, beside: false, p: null, hit: true, gate: "車身擋到路", urgent: edge.ttc <= K.URGENT_TTC, young: false, confirmed: ok || wasConfirmed, confirmedNow: ok, ttc: edge.ttc });
        continue;
      }
      const low = tr.rawLabel === "person" && !steady ? this.lowAhead(rows, W, Hf, horizonY, off) : null;
      if (!s && low != null) {
        const ok = this.confirm(id, now, true, low <= K.URGENT_TTC);
        out.set(id, { steady, beside: false, p: null, hit: true, gate: "矮的人在前面", urgent: low <= K.URGENT_TTC, young: false, confirmed: ok || wasConfirmed, confirmedNow: ok, ttc: low });
        continue;
      }
      if (!s && pop) {
        const ok = this.confirm(id, now, true, true);
        out.set(id, { steady, beside: false, p: null, hit: true, gate: "突然出現", urgent: true, young: true, confirmed: ok || wasConfirmed, confirmedNow: ok, ttc: null });
        continue;
      }
      if (!s) { out.set(id, { steady, beside, p: null, hit: false, gate: null, urgent: false, young: false, confirmed: wasConfirmed, ttc: null }); continue; }
      // v3.4：「剛出現」從第一次看到完整的框算起（train_final.young_flags）；補的框不能把這段時間提早用掉
      const fs = this.firstSample.get(id) ?? { t: now, whole: false };
      if (!fs.whole && !cur.fix.cut[0] && !cur.fix.cut[1]) { fs.t = now; fs.whole = true; }
      this.firstSample.set(id, fs);
      // v3.5：young＝2 表示正從畫面左右邊走進來，用較低的門檻（hybrid_system.P_ENTER）
      if (cur.fix.cut[1]) this.sideAt.set(id, now);
      const young = now - fs.t < K.YOUNG_SEC ? (now - (this.sideAt.get(id) ?? -9) < K.YOUNG_SEC ? 2 : 1) : 0;
      const p = this.predict(s.raw);
      let [hit, gate] = this.frameDecision(p, s.mf, s.r, young, s.recent, !!cur.fix.cut[1]);
      if (HybridJudge.REGROWN && hit && !young && tr.rawLabel === "person" && !s.recent[3] && this.regrown(rows)) [hit, gate] = [false, "剛走回畫面"];
      // v3.13 本來就在前面 2.5 秒以上的人被擋住再出現：畫面太少，AI 會把鏡頭晃動當成靠近。數學說沒有在靠近就先等
      if (hit && young && tr.rawLabel === "person" && fs.t - this.bornAt.get(id) >= 2.5 && !(s.ttc != null && s.ttc <= K.WARN_TTC)) [hit, gate] = [false, "剛走回畫面"];
      const byWidth = HybridJudge.BY_WIDTH && !hit && !steady && tr.rawLabel === "person" && this.enteringByWidth(id, rows, W, Hf, f, off[0]);
      if (byWidth) [hit, gate] = [true, "走進面前"];
      if (pop && !hit) [hit, gate] = [true, "突然出現"];
      const rush = !hit && this.rushing(tr.rawLabel, s.mf, tr.distanceM);
      if (rush) [hit, gate] = [true, "車子衝過來"];
      if (!hit && low != null) { [hit, gate] = [true, "矮的人在前面"]; s.ttc = low; }
      if (!CLEAR_GATES.has(gate)) this.clearSince.delete(id);
      else if (!this.clearSince.has(id)) this.clearSince.set(id, now);
      if (this.clearSince.has(id) && now - this.clearSince.get(id) >= K.CONFIRM_SEC - 1e-9) {
        this.confirmedAt.delete(id);
        wasConfirmed = false;
      }
      const urgent = this.isUrgent(p, s.mf, young, s.recent) || rush || byWidth || pop || low != null && low <= K.URGENT_TTC;
      const confirmedNow = this.confirm(id, now, hit, urgent);
      out.set(id, { road, roadPx: road && this.pathOnScreen(id, road, W, f, cam, horizonY, off[1], tr.box[3] >= Hf - K.EDGE ? null : tr.box[3]), steady, p, hit, gate, urgent, young: !!young, confirmed: confirmedNow || wasConfirmed, confirmedNow, ttc: s.ttc, raw: s.raw, mf: s.mf, r: s.r, recent: s.recent });
    }
    for (const id of [...this.hist.keys()]) {          // 太久沒看到的軌跡丟掉
      const rows = this.hist.get(id);
      if (!seen.has(id) && now - rows[rows.length - 1].t > 2 * K.WINDOW) {
        for (const m of [this.hist, this.firstSample, this.streak, this.clearSince, this.ground, this.tops, this.steadyAt, this.confirmedAt, this.sides, this.sideAt, this.cutM, this.fillAt, this.bornAt, this.besideAt]) m.delete(id);
      }
    }
    return out;
  }

  // 腳出畫面後的距離：用面積換算會一下子少 27%，用頭頂高度換算則偏遠；兩個誤差方向相反，取平均（程式/head_dist.py，34 支影片用走路速度往前推來對照）。
  // 頭頂靠近地平線時（矮的人、手機朝下）頭頂法會算成十幾公尺，所以不能比畫面下緣的地面還遠。只改公尺數，過近分級和會不會撞不變
  cutDistance(r, now) {
    if (r.rawLabel !== "person" || r.isPredicted || !Number.isFinite(r.distanceM)) return;
    const q = this.ground.get(r.trackId)?.pts.at(-1), last = this.cutM.get(r.trackId), dt = last ? now - last.t : Infinity;
    let d = r.distanceM;
    if (r.truncated?.length && r.box[1] > 3 && q?.t === now) {
      if (!q.cut) d = q.Z;                             // 只是貼近畫面邊緣、頭腳都還看得到：框高就是整個人的高度，直接用
      else if (r.truncated.includes("bottom")) d = (d + Math.min(q.Z, Math.max(q.far, d))) / 2;
    }
    // 切到邊時每一格可能換算法（框高、面積、平均），公尺數會來回跳：和「上一格的距離扣掉走近的速度」各半平均（程式/dist_flip.py、cut_dist.py）
    if (r.truncated?.length && dt <= 0.6) {
      const moved = Number.isFinite(r.speedMs) ? r.speedMs * dt * (r.heading === "near" ? -1 : r.heading === "away" ? 1 : 0) : 0;
      d = (d + Math.max(last.d + moved, 0.3)) / 2;
    }
    r.distanceM = d;
    this.cutM.set(r.trackId, { t: now, d });
  }

  // 把混合判斷套到偵測器的結果上：會不會撞（inCollisionZone）改由混合系統決定；
  // 只有 AI 判斷危險、數學算不出 TTC 時，用 AI 機率決定警示等級（決策規則 v2 第 6.2 節：注意 3.0／危險 2.4／停 1.8 秒）
  apply(results, now, W, Hf, cam, pitchDeg = null, motion = null) {
    const K = this.K, judged = this.update(results, now, W, Hf, cam, pitchDeg, motion);
    for (const r of results) {
      const j = judged.get(r.trackId);
      if (!j) continue;              // 不是行人／車輛：照原本的數學判斷
      this.cutDistance(r, now);
      r.hybrid = { p: j.p, hit: j.hit, gate: j.gate, confirmed: j.confirmed, steady: j.steady, roadPx: j.roadPx };
      // 這一幀框被左右或上緣切到，混合系統沒有樣本：沿用原本純數學的判斷（它會處理貼邊的框），不能蓋成「不會撞」。
      // 否則斜向走來、一直貼著畫面邊緣的人會漏報。跟隨中（距離沒變）的人除外
      if (j.p == null && !j.confirmed && !j.steady) {
        if (j.beside) this.besideAt.set(r.trackId, now);
        // 框晃一下沒貼到邊，那一格會變成沒有判斷、紅框閃一下：剛才還在旁邊經過的，要連續兩次都不是才算
        if (HybridJudge.SIDE_PASS && now - (this.besideAt.get(r.trackId) ?? -9) < HybridJudge.BESIDE_HOLD) { r.inCollisionZone = false; r.hybrid.gate = "貼邊經過"; }
        continue;
      }
      r.inCollisionZone = j.confirmed;
      if (!j.confirmed) continue;
      // 分級：數學算得出 TTC 就照 TTC（> 3 秒的提早警示最多到「注意」，決策規則 6.1）；算不出來才用 AI 機率（6.2）
      const inFront = j.gate === "走進面前" || j.gate === "塞滿畫面" || j.gate === "突然出現";
      const tier = inFront ? K.URGENT_TTC : j.ttc != null ? Math.min(j.ttc, K.TTC_MAX)
        : j.p == null ? K.TTC_MAX : j.p >= K.P_HIGH ? K.URGENT_TTC : j.p >= K.P_MID ? DANGER_TTC : K.TTC_MAX;
      r.ttcSec = Math.min(Number.isFinite(r.ttcSec) ? r.ttcSec : Infinity, tier);
    }
    return results;
  }
}
