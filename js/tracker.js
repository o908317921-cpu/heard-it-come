// 多目標追蹤：ByteTrack 精簡版（取代 Python 版 Ultralytics 內建的 ByteTrack / BoT-SORT）。
//
// ByteTrack 的關鍵是「兩階段配對」：
//   第一階段：信心度高的偵測框，和所有軌跡（包含剛遺失的）依重疊度配對。
//   第二階段：信心度低的偵測框（例如被擋住一半的人），只和還在追蹤中的軌跡配對，
//            讓已知的物體即使這一幀看得不清楚也能延續，ID 不會改變。
// 配對前先用每條軌跡的速度推算它現在的位置，並加上鏡頭轉動造成的畫面位移（全域運動補償）。
import { C } from "./config.js";
import { computeIou } from "./analysis.js";

function shiftBox(box, dx, dy) {
  return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy];
}

// 依成本由小到大貪婪配對；cost(t, d) 回傳 Infinity 代表不能配
function greedyMatch(tracks, dets, cost, maxCost) {
  const pairs = [];
  tracks.forEach((t, ti) => dets.forEach((d, di) => {
    const c = cost(t, d);
    if (c <= maxCost) pairs.push([c, ti, di]);
  }));
  pairs.sort((a, b) => a[0] - b[0]);
  const usedT = new Set(), usedD = new Set(), matches = [];
  for (const [, ti, di] of pairs) {
    if (usedT.has(ti) || usedD.has(di)) continue;
    usedT.add(ti); usedD.add(di);
    matches.push([tracks[ti], dets[di]]);
  }
  return {
    matches,
    restTracks: tracks.filter((_, i) => !usedT.has(i)),
    restDets: dets.filter((_, i) => !usedD.has(i)),
  };
}

// 同一台機車一下說汽車、一下說行人：由這條軌跡最近的辨識投票決定。分兩種用途：
// rawLabel（判斷用，決定用哪把尺量距離）只在車種之間投；name（畫面和語音叫的名字）人和車一起投。
// 分開是因為實測人和車混著投去做判斷，辨識改變時會慢一拍、多一次誤報
const VEHICLES = [["car", "bus", "truck"], ["bicycle", "motorcycle"]], NAMES = ["person", ...VEHICLES.flat()];
function vote(t, slot, kind, d) {
  const v = (t[slot] ??= { n: {}, now: null });
  for (const k of kind) v.n[k] = (v.n[k] ?? 0) * C.CLASS_VOTE_DECAY + (k === d.rawLabel ? d.score : 0);
  const best = kind.reduce((a, b) => (v.n[b] > v.n[a] ? b : a), d.rawLabel);
  // 票數接近時（小貨車常常這樣）不換，領先夠多才換
  if (!kind.includes(v.now) || v.n[best] > C.CLASS_VOTE_LEAD * v.n[v.now]) v.now = best;
  return v.now;
}
function votedLabel(t, d, overlap = 1) {
  if (overlap < C.CLASS_VOTE_MIN_IOU) t.votes = t.names = undefined;      // 框差很多：可能追到別的東西上了，重新投
  if (!NAMES.includes(d.rawLabel)) {
    // 認了好一陣子的機車、行人，偶爾一格被認成椅子或狗：一樣要投票贏了才換，判斷用的類別也先沿用
    const name = t.names && vote(t, "names", [...NAMES, d.rawLabel], d);
    return NAMES.includes(name) ? { ...d, rawLabel: t.judged, name } : d;
  }
  const kind = VEHICLES.find(k => k.includes(d.rawLabel));
  t.judged = kind ? vote(t, "votes", kind, d) : d.rawLabel;
  return { ...d, rawLabel: t.judged, name: vote(t, "names", NAMES, d) };
}

export class ByteTracker {
  constructor() {
    this.reset();
  }

  reset() {
    this.tracks = [];
    this.nextId = 1;
    this.frameId = 0;
  }

  // dets：[{box, score, rawLabel, ...}]；now：秒；camera：鏡頭轉動造成的畫面位移速度 {vx, vy}
  // 回傳這一次確認追蹤到的 [{id, det}]
  update(dets, now, camera = { vx: 0, vy: 0 }) {
    this.frameId++;
    const highThresh = Math.min(...Object.values(C.CLASS_CONF_THRESHOLDS));
    const high = dets.filter(d => d.score >= highThresh || d.nearBike);
    const low = dets.filter(d => d.score < highThresh && !d.nearBike && d.score >= C.TRACK_LOW_CONF);

    // 用速度推算每條軌跡現在的位置（物體自己的速度＋鏡頭轉動）
    const useOffset = C.TRACK_GMC_OFFSET && Number.isFinite(camera.offsetX) && Number.isFinite(camera.offsetY);
    // 鏡頭從上次看到這條軌跡到現在，實際讓畫面移動了多少
    const camShift = t => (useOffset && Number.isFinite(t.camX)
      ? [camera.offsetX - t.camX, camera.offsetY - t.camY] : [camera.vx * (now - t.time), camera.vy * (now - t.time)]);
    for (const t of this.tracks) {
      const dt = Math.max(0, now - t.time), [sx, sy] = camShift(t);
      t.predicted = shiftBox(t.box, t.vx * dt + sx, t.vy * dt + sy);
    }
    const iouCost = (t, d) => 1 - computeIou(t.predicted, d.box);
    const fusedCost = (t, d) => 1 - computeIou(t.predicted, d.box) * d.score;

    const confirmed = this.tracks.filter(t => t.confirmed);
    const unconfirmed = this.tracks.filter(t => !t.confirmed);
    const output = [];
    // 實驗三（消融）：不用 ByteTrack，改成只用框重疊率配對一次、低信心框不延續（等同報告的 v3 貪婪配對）
    if (C.ABLATE_TRACKER) return this.greedyOnly(high, iouCost, now, camera);
    const apply = (t, d) => {
      const dt = now - t.time, overlap = computeIou(t.predicted, d.box);
      if (dt > 0.02) {
        // 速度存「扣掉鏡頭轉動」之後的值，推算時再加回當下的鏡頭轉動
        const cx = (d.box[0] + d.box[2]) / 2 - (t.box[0] + t.box[2]) / 2;
        const cy = (d.box[1] + d.box[3]) / 2 - (t.box[1] + t.box[3]) / 2;
        const a = t.hits > 1 ? 0.5 : 1, [sx, sy] = camShift(t);
        t.vx = (1 - a) * t.vx + a * (cx - sx) / dt;
        t.vy = (1 - a) * t.vy + a * (cy - sy) / dt;
      }
      Object.assign(t, { box: d.box, time: now, lastFrame: this.frameId, lost: false, rawLabel: d.rawLabel, camX: camera.offsetX, camY: camera.offsetY });
      t.hits++;
      output.push({ id: t.id, det: votedLabel(t, d, overlap) });
    };

    // 第一階段：高信心框 ↔ 所有已確認軌跡（含剛遺失的）
    const first = greedyMatch(confirmed, high, fusedCost, C.TRACK_MATCH_THRESH);
    first.matches.forEach(([t, d]) => apply(t, d));
    // 走路時鏡頭忽左忽右，推算的位置會跑掉：剛剛才看到的軌跡，和沒配到的高信心框再用「上次的位置」試一次。人只配人、車只配車、盆栽只配盆栽（障礙物信心低，以前跟丟一次就再也接不回來：126 號）
    // 高矮差太多就不是同一個：剛走出畫面的人，編號不能被後面走來的人接走，不然「停」不會再念
    const sameSize = (a, b) => { const r = (a[3] - a[1]) / (b[3] - b[1]); return r > 0.8 && r < 1.25; };
    const kindOf = o => VEHICLES.some(k => k.includes(o.rawLabel)) ? "v" : o.rawLabel;
    const lastCost = (t, d) => (kindOf(t) !== kindOf(d) || !sameSize(t.box, d.box) ? Infinity : 1 - Math.max(computeIou(t.predicted, d.box), computeIou(t.box, d.box)));
    const again = greedyMatch(first.restTracks.filter(t => now - t.time <= C.TRACK_LOST_HOLD_SEC), first.restDets, lastCost, 1 - C.TRACK_LAST_MIN_IOU);
    again.matches.forEach(([t, d]) => apply(t, d));
    const unmatched = new Set(again.matches.map(([t]) => t));
    first.restTracks = first.restTracks.filter(t => !unmatched.has(t));
    first.restDets = again.restDets;
    // 第二階段：低信心框 ↔ 還在追蹤中（沒有遺失）的軌跡
    const active = first.restTracks.filter(t => !t.lost);
    const second = greedyMatch(active, low, iouCost, 0.5);
    second.matches.forEach(([t, d]) => apply(t, d));
    for (const t of second.restTracks) t.lost = true;
    // 上一次才出現的新軌跡：這一次再看到才確認，避免單幀誤判建立新物體
    // 不乘信心：以前信心 0.4 的機車兩次要重疊 75% 才算同一台，走路一晃就重數，一直滿不了三次（程式/box_drop.py）
    const third = greedyMatch(unconfirmed, first.restDets, (t, d) => Math.min(fusedCost(t, d) - 0.7, lastCost(t, d) - 1 + C.TRACK_LAST_MIN_IOU), 0);
    third.matches.forEach(([t, d]) => {
      // 這一次看得很清楚（或人已經在面前）就馬上算數，和第一次出現的規則一樣；以前先看到一次模糊的，反而要等滿三次
      if (t.hits + 1 >= C.TRACK_CONFIRM_HITS || d.score >= C.TRACK_INSTANT_CONF || d.near) { t.confirmed = true; apply(t, d); return; }
      // 還沒看到足夠的次數：更新位置，但先不算數
      const before = output.length;
      apply(t, d);
      output.length = before;
    });
    const dropped = new Set(third.restTracks);

    // 剩下的高信心框建立新軌跡（第一次偵測時直接確認）
    for (const d of third.restDets) {
      if (!d.nearBike && d.score < (C.CLASS_CONF_THRESHOLDS[d.rawLabel] ?? C.TRACK_NEW_CONF)) continue;
      const t = { id: this.nextId++, box: d.box, vx: 0, vy: 0, time: now, lastFrame: this.frameId, camX: camera.offsetX, camY: camera.offsetY,
                  hits: 1, lost: false, confirmed: d.score >= C.TRACK_INSTANT_CONF || !!d.near, rawLabel: d.rawLabel };
      this.tracks.push(t);
      votedLabel(t, d);
      if (t.confirmed) output.push({ id: t.id, det: d });
    }
    this.tracks = this.tracks.filter(t => !dropped.has(t) && this.frameId - t.lastFrame <= C.TRACK_BUFFER_FRAMES);
    return output;
  }

  // 消融用的簡單追蹤：高信心框 ↔ 所有軌跡，框重疊率配對一次；沒配到的框直接建立新軌跡
  greedyOnly(high, iouCost, now, camera) {
    const output = [];
    const { matches, restDets } = greedyMatch(this.tracks, high, iouCost, 0.7);
    for (const [t, d] of matches) {
      const dt = now - t.time;
      if (dt > 0.02) {
        t.vx = ((d.box[0] + d.box[2]) / 2 - (t.box[0] + t.box[2]) / 2) / dt - camera.vx;
        t.vy = ((d.box[1] + d.box[3]) / 2 - (t.box[1] + t.box[3]) / 2) / dt - camera.vy;
      }
      Object.assign(t, { box: d.box, time: now, lastFrame: this.frameId, lost: false, rawLabel: d.rawLabel, confirmed: true });
      t.hits++;
      output.push({ id: t.id, det: d });
    }
    for (const d of restDets) {
      if (d.score < (C.CLASS_CONF_THRESHOLDS[d.rawLabel] ?? C.TRACK_NEW_CONF)) continue;
      const t = { id: this.nextId++, box: d.box, vx: 0, vy: 0, time: now, lastFrame: this.frameId, hits: 1, lost: false, confirmed: true, rawLabel: d.rawLabel };
      this.tracks.push(t);
      output.push({ id: t.id, det: d });
    }
    this.tracks = this.tracks.filter(t => this.frameId - t.lastFrame <= C.TRACK_BUFFER_FRAMES);
    return output;
  }
}
