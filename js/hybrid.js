// Heard It Come：數學＋AI 混合碰撞判斷（決策規則 v2.2）。
// 每一幀、每一個人：數學（1/h 回歸 TTC、x/h 落點、CPA、軌跡直線程度 r；腳被切掉時改用頭頂）與
// AI（最近 1 秒原始框 → 梯度提升 → 校準後碰撞機率 p）同時計算，依決策表合併，再經確認才算會撞上。
// 與離線驗證的 Python 程式（AI碰撞模型_市賽/程式/hybrid_system.py、train_final.py）逐行對應；
// tests/hybrid-parity.mjs 用同一批影片的原始框比對兩邊每一幀的結果。
// 模型與決策門檻來自 models/hybrid-model.json（由 程式/export_model.py 產生）。

// ---------- 小工具（與 numpy 相同的定義） ----------
function median(a) {
  const s = Float64Array.from(a).sort(), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}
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
export function theilSen(ts, ys) {
  const slopes = [];
  for (let i = 0; i < ts.length; i++) for (let j = i + 1; j < ts.length; j++) {
    const dt = ts[j] - ts[i];
    if (dt > 0) slopes.push((ys[j] - ys[i]) / dt);
  }
  if (!slopes.length) return null;
  const slope = median(slopes), last = ts[ts.length - 1];
  return [median(ys.map((y, k) => y + slope * (last - ts[k]))), slope];
}

const DANGER_TTC = 2.4;           // 「危險」等級（原系統 TTC_WARN_SEC）；只有 AI 判斷時用 p 對應等級

export class HybridJudge {
  // spec：hybrid-model.json 的內容
  constructor(spec) {
    this.spec = spec;
    this.K = spec.const;
    this.hist = new Map();        // 軌跡編號 → [{t, x1, y1, x2, y2, predicted}]
    this.firstSample = new Map(); // 軌跡編號 → 第一次算得出樣本的時間（v2.1「剛出現」）
    this.streak = new Map();      // 軌跡編號 → 連續判定會撞上的時間
    this.confirmedAt = new Map(); // 軌跡編號 → 最近一次確認會撞上的時間（解除要連續 RELEASE_SEC 不危險）
  }

  static RELEASE_SEC = 0.5;       // 決策規則 v2 第 7 節：連續 0.5 秒不危險才解除，警報才不會一閃一閃

  hitRadius(ttc) {
    const K = this.K, a = Math.min(Math.max((ttc - K.TTC_URGENT) / (K.TTC_MAX - K.TTC_URGENT), 0), 1);
    return K.R_NEAR + (K.R_FAR - K.R_NEAR) * a;
  }

  usable(p, W, Hf) {
    const E = this.K.EDGE;
    return !p.predicted && p.y1 > E && p.y2 < Hf - E && p.x1 > E && p.x2 < W - E;
  }
  usableNear(p, W) {              // 腳被切掉可以（改用頭頂），頭頂與左右不行
    const E = this.K.EDGE;
    return !p.predicted && p.y1 > E && p.x1 > E && p.x2 < W - E;
  }

  // 最近 1 秒的原始框 → 10 個時間點 × [中心橫向/寬−0.5, 上緣/高, 下緣/高, 框寬/寬] = 40 個數字
  rawSequence(win, tNow, W, Hf) {
    const K = this.K, ts = win.map(q => q.t), n = K.STEPS;
    const grid = Array.from({ length: n }, (_, i) => tNow - K.WINDOW + K.WINDOW * i / (n - 1));
    const cols = [win.map(q => (q.x1 + q.x2) / 2 / W - 0.5), win.map(q => q.y1 / Hf), win.map(q => q.y2 / Hf), win.map(q => (q.x2 - q.x1) / W)];
    return cols.flatMap(c => grid.map(g => interp(g, ts, c)));
  }

  // 框完整時：與原演算法相同的 TTC、落點、CPA、偏離角（collision_offline.judge_rules）
  judgeRules(win, W, f, H) {
    const t = win.map(q => q.t), xc = win.map(q => (q.x1 + q.x2) / 2 - W / 2), h = win.map(q => q.y2 - q.y1);
    const fu = theilSen(t, xc.map((x, i) => x / h[i])), fv = theilSen(t, h.map(v => f / v)), fb = theilSen(t, xc.map(x => Math.atan(x / f)));
    if (!fu || !fv || !fb) return null;
    const [u0, du] = fu, [v0, dv] = fv, db = fb[1];
    if (dv >= 0) return null;
    const ttc = -v0 / dv;
    const sStar = Math.max(0, -(u0 * du + v0 * dv) / (du * du + dv * dv));
    return { ttc, landing: (u0 + du * ttc) * H, cpa: Math.hypot(u0 + du * sStar, v0 + dv * sStar) * H,
             miss: Math.abs(ttc * db), lateral: u0 * H };
  }

  // 腳被切掉時：頭頂到地平線 d = f·(H − 鏡頭高)／Z（train_final.judge_top）。horizonY：地平線在畫面的位置
  judgeTop(win, W, f, H, cam, horizonY) {
    if (H - cam < 0.1) return null;
    const d = win.map(q => horizonY - q.y1);
    if (d.some(v => v < 5)) return null;
    const t = win.map(q => q.t), Z = d.map(v => f * (H - cam) / v);
    const X = win.map((q, i) => ((q.x1 + q.x2) / 2 - W / 2) * Z[i] / f);
    const fz = theilSen(t, Z), fx = theilSen(t, X);
    if (!fz || !fx || fz[1] >= 0) return null;
    const [z0, dz] = fz, [x0, dx] = fx, ttc = z0 / -dz, land = x0 + dx * ttc;
    const sStar = Math.max(0, -(x0 * dx + z0 * dz) / (dx * dx + dz * dz));
    return { ttc, landing: land, cpa: Math.hypot(x0 + dx * sStar, z0 + dz * sStar), miss: Math.abs(land) / z0, lateral: x0 };
  }

  // 軌跡直線程度 r＝殘差穩健標準差 ÷ 正常抖動（v 與 u 取大者）
  straightness(win, W, f) {
    const K = this.K, t = win.map(q => q.t), h = win.map(q => q.y2 - q.y1), x = win.map(q => (q.x1 + q.x2) / 2 - W / 2);
    const last = t[t.length - 1], hm = median(h), xm = median(x.map(Math.abs));
    let out = 0;
    for (const [series, sig] of [[h.map(v => f / v), f * K.SIG_H_PX / hm ** 2],
                                 [x.map((v, i) => v / h[i]), Math.hypot(K.SIG_X_PX / hm, xm * K.SIG_H_PX / hm ** 2)]]) {
      const fit = theilSen(t, series);
      if (!fit) return null;
      const res = series.map((s, i) => s - (fit[0] + fit[1] * (t[i] - last)));
      const mr = median(res);
      out = Math.max(out, 1.4826 * median(res.map(v => Math.abs(v - mr))) / sig);
    }
    return out;
  }

  predict(raw) {
    const m = this.spec.model;
    let s = m.baseline;
    for (const tr of m.trees) {
      let k = 0;
      while (!tr.leaf[k]) k = raw[tr.f[k]] <= tr.t[k] ? tr.l[k] : tr.r[k];
      s += tr.v[k];
    }
    const c = this.spec.calibrator;
    return interp(1 / (1 + Math.exp(-s)), c.x, c.y);
  }

  // 一幀會不會撞（hybrid_system.frame_hit）。mf = [1/TTC, |落點|, CPA, 偏離角, |目前橫向|, 框高比]
  frameHit(p, mf, r, young) {
    const K = this.K;
    if (young) return p >= K.P_MID;
    const ttc = mf[0] > 0 ? 1 / mf[0] : null, L = mf[1];
    const shape = r == null ? "直" : r <= K.R_STRAIGHT ? "直" : r > K.R_CURVED ? "彎" : "略彎";
    if (ttc != null && ttc <= K.SAFETY_TTC && (L <= this.hitRadius(ttc) || p >= K.P_LOW)) return true;   // 安全網
    if (ttc == null) return p >= K.P_MID;
    if (ttc > K.WARN_TTC) return p >= K.P_HIGH || (ttc <= K.EARLY_TTC && shape === "彎" && p >= K.P_MID);
    if (L <= this.hitRadius(ttc)) return true;                 // A、B 區
    if (L <= K.ZONE_C) return p >= K.P_LOW;                    // C 區
    if (L <= K.ZONE_D) return { 直: false, 略彎: p >= K.P_MID, 彎: p >= K.P_LOW }[shape];   // D 區
    return { 直: false, 略彎: p >= K.P_HIGH, 彎: p >= K.P_MID }[shape];                       // E 區
  }

  isUrgent(p, mf, young) {
    const K = this.K;
    return (mf[0] > 0 && 1 / mf[0] <= K.URGENT_TTC) || (young && p >= K.P_HIGH);
  }

  // 一條軌跡在這一幀的樣本（train_final.track_samples，答案欄除外）；這一幀不能用時回傳 null
  sample(rows, W, Hf, f, H, cam, horizonY) {
    const K = this.K, p = rows[rows.length - 1];
    if (!this.usableNear(p, W)) return null;
    const meas = rows.filter(q => this.usableNear(q, W) && q.t > p.t - K.WINDOW);
    if (meas.length < K.MIN_PTS) return null;
    let feat, r, hRatio;
    if (meas.every(q => this.usable(q, W, Hf))) {
      feat = this.judgeRules(meas, W, f, H);
      r = this.straightness(meas, W, f);
      hRatio = (p.y2 - p.y1) / Hf;
    } else {
      feat = this.judgeTop(meas, W, f, H, cam, horizonY);
      r = null;
      hRatio = H - cam >= 0.1 ? (horizonY - p.y1) * H / (H - cam) / Hf : 1.0;
    }
    const mf = feat
      ? [Math.min(Math.max(1 / feat.ttc, 0), 2), Math.min(Math.abs(feat.landing), 3), Math.min(feat.cpa, 3),
         Math.min(feat.miss, 1), Math.min(Math.abs(feat.lateral), 3), hRatio]
      : [0, 3, 3, 1, 3, hRatio];
    return { raw: this.rawSequence(meas, p.t, W, Hf), mf, r, ttc: feat ? feat.ttc : null };
  }

  // 每一幀呼叫一次。tracks：[{trackId, rawLabel, box:[x1,y1,x2,y2], isPredicted}]；
  // cam：鏡頭離地高度（m）；pitchDeg：鏡頭俯仰角（正＝朝上，null＝當作水平）。
  // 回傳 Map 軌跡編號 → {p, hit, urgent, young, confirmed, ttc}
  update(tracks, now, W, Hf, cam, pitchDeg = null) {
    const K = this.K, f = K.FOCAL_640 * Math.max(W, Hf) / K.MAX_SIDE;
    const horizonY = Hf / 2 + f * Math.tan(((pitchDeg ?? 0) * Math.PI) / 180);   // 鏡頭朝上時地平線在中線下方
    const out = new Map(), seen = new Set();
    for (const tr of tracks) {
      const H = K.HEIGHT_M[tr.rawLabel];
      if (H == null) continue;
      const id = tr.trackId;
      seen.add(id);
      const [x1, y1, x2, y2] = tr.box;
      const rows = (this.hist.get(id) ?? []).filter(q => q.t > now - 2 * K.WINDOW);
      rows.push({ t: now, x1, y1, x2, y2, predicted: !!tr.isPredicted });
      this.hist.set(id, rows);
      const s = this.sample(rows, W, Hf, f, H, cam, horizonY);
      const wasConfirmed = this.confirmedAt.has(id) && now - this.confirmedAt.get(id) <= HybridJudge.RELEASE_SEC;
      if (!s) { out.set(id, { p: null, hit: false, urgent: false, young: false, confirmed: wasConfirmed, ttc: null }); continue; }
      if (!this.firstSample.has(id)) this.firstSample.set(id, now);
      const young = now - this.firstSample.get(id) < K.YOUNG_SEC;
      const p = this.predict(s.raw);
      const hit = this.frameHit(p, s.mf, s.r, young);
      const urgent = this.isUrgent(p, s.mf, young);
      const st = this.streak.get(id) ?? [];
      if (hit) st.push(now); else st.length = 0;
      this.streak.set(id, st);
      const need = urgent ? K.CONFIRM_URGENT : K.CONFIRM_SEC;
      const confirmedNow = hit && st.length >= K.CONFIRM_HITS && st[st.length - 1] - st[0] >= need - 1e-9;
      if (confirmedNow) this.confirmedAt.set(id, now);
      out.set(id, { p, hit, urgent, young, confirmed: confirmedNow || wasConfirmed, confirmedNow, ttc: s.ttc, raw: s.raw, mf: s.mf, r: s.r });
    }
    for (const id of [...this.hist.keys()]) {          // 太久沒看到的軌跡丟掉
      const rows = this.hist.get(id);
      if (!seen.has(id) && now - rows[rows.length - 1].t > 2 * K.WINDOW) {
        for (const m of [this.hist, this.firstSample, this.streak, this.confirmedAt]) m.delete(id);
      }
    }
    return out;
  }

  // 把混合判斷套到偵測器的結果上：會不會撞（inCollisionZone）改由混合系統決定；
  // 只有 AI 判斷危險、數學算不出 TTC 時，用 AI 機率決定警示等級（決策規則 v2 第 6.2 節：注意 3.0／危險 2.4／停 1.8 秒）
  apply(results, now, W, Hf, cam, pitchDeg = null) {
    const K = this.K, judged = this.update(results, now, W, Hf, cam, pitchDeg);
    for (const r of results) {
      const j = judged.get(r.trackId);
      if (!j) continue;              // 不是行人／車輛：照原本的數學判斷
      r.hybrid = { p: j.p, hit: j.hit, confirmed: j.confirmed };
      r.inCollisionZone = j.confirmed;
      if (!j.confirmed) continue;
      const aiTier = j.p == null ? K.TTC_MAX : j.p >= K.P_HIGH ? K.URGENT_TTC : j.p >= K.P_MID ? DANGER_TTC : K.TTC_MAX;
      const mathTtc = j.ttc != null && j.ttc <= K.TTC_MAX ? j.ttc : Infinity;
      r.ttcSec = Math.min(Number.isFinite(r.ttcSec) ? r.ttcSec : Infinity, mathTtc, aiTier);
    }
    return results;
  }
}
