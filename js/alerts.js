// 警報規則（對應 blindnav/alerts.py）：把每一幀的偵測結果轉成語音、警示音與橫幅。
import { C, fmt } from "./config.js";
import { BEEP_LEVELS, beepLevel, beepPattern, ttcIsMeaningful } from "./analysis.js";

// 速度的文字描述，例如「1.4 m/s」「2.3 m/s（橫越）」；還量不到時不猜
export function speedDescription(tr) {
  // 椅子這類不會自己動的東西：畫面裡變快是因為使用者在走，說它「速度快」會像它朝人衝過來
  if (C.OBSTACLE_CLASSES.includes(tr.rawLabel) && tr.speedLevel !== "slow") return "你正在靠近";
  const text = Number.isFinite(tr.speedMs) ? `${tr.speedMs.toFixed(1)} m/s` : "速度測量中";
  const way = tr.speedMs >= C.GROUND_MIN_SPEED_M_S && { near: "靠近", cross: "橫越", away: "遠離" }[tr.heading];
  return way ? `${text}（${way}）` : text;
}

// 幾秒後會撞上；判斷不會撞上的回傳 null（框上的字、風險欄都用這個，才不會寫「0.5 秒」旁邊卻說沒事）
export const hitSec = tr => (tr.inCollisionZone && tr.ttcSec <= C.TTC_DANGER_SEC ? tr.ttcSec : null);

// 說明碰撞風險主要是被什麼拉高的，顯示在進度條下方
export function riskReasonText(tr) {
  const reasons = [];
  if (tr.proximityLevel !== "GREEN") reasons.push(`距離${C.PROXIMITY_TEXT[tr.proximityLevel]}`);
  if (tr.speedLevel !== "slow") reasons.push(Number.isFinite(tr.speedMs) ? speedDescription(tr) : tr.speedSource === "lateral" ? "正在橫越" : "正在變近");
  if (Number.isFinite(tr.ttcSec) && tr.ttcSec <= C.TTC_DANGER_SEC && tr.inCollisionZone) reasons.push("即將撞上");
  return reasons.join("、");
}

// 畫面中最近的東西，供「最近距離」進度條使用。以前只看行人：汽車在 1.4 公尺紅框，儀表卻寫 7.7 公尺的行人
export function nearestInfo(tracks) {
  if (!tracks.length) return null;
  const meters = tr => (Number.isFinite(tr.distanceM) ? tr.distanceM : Infinity);
  const tr = tracks.reduce((a, b) => (meters(b) < meters(a) || meters(b) === meters(a) && b.occupancyRatio > a.occupancyRatio ? b : a));
  return { label: tr.label, proximity: tr.proximityLevel, level: alertLevelOf(tr), distanceM: tr.distanceM, direction: tr.horizontalPosition,
           fill: tr.occupancyRatio / (C.PROXIMITY_FULL_RATIO * (C.PROXIMITY_CLASS_SCALE[tr.rawLabel] ?? 1)) };
}

// 「值得注意」的物體（畫面上有綠框和公尺數）：行人、就在附近、狀態非安全、正在移動，或有 TTC 量測
export function isTrackOfInterest(tr) {
  return tr.rawLabel === "person" || tr.distanceM <= C.ATTENTION_NEAR_M || alertLevelOf(tr) !== "SAFE" || tr.proximityLevel !== "GREEN"
    || tr.speedLevel !== "slow" || tr.speedPctS > C.ATTENTION_GROWTH_PCT_S || ttcIsMeaningful(tr.ttcSec);
}

// 畫面上框的顏色跟語音同一套分級：SAFE（綠）→ NOTICE（注意）→ DANGER（危險，或擋在路上很近）→ STOP（停）
export function alertLevelOf(tr) {
  const hit = tr.inCollisionZone && Number.isFinite(tr.ttcSec), near = tr.proximityLevel === "RED" && tr.onCourse !== false;
  if (hit && tr.ttcSec <= C.TTC_URGENT_SEC) return "STOP";
  if (hit && tr.ttcSec <= C.TTC_WARN_SEC || near && !tr.followed) return "DANGER";
  if (hit && tr.ttcSec <= C.TTC_DANGER_SEC || near) return "NOTICE";     // followed：跟在他後面走，提醒過就不響了，框也退回「注意」
  return "SAFE";
}

// 畫面上的風險百分比要和警報是同一個判斷：有 AI 機率就用它，再照最後的等級分段（綠 0–34、黃 35–59、橙紅 60–100）。
// 三段不能重疊：以前綠框會寫 59%、旁邊的黃框寫 35%，看起來安全的反而比較危險。AI 原始機率在 hybrid.p，匯出的紀錄裡有
export function riskFromLevel(tr) {
  const level = alertLevelOf(tr), p = tr.hybrid?.p != null ? tr.hybrid.p * 100 : tr.collisionProbability;
  const [low, high] = level === "SAFE" ? [0, C.PROBABILITY_ORANGE_PCT - 1] : level === "NOTICE" ? [C.PROBABILITY_ORANGE_PCT, C.PROBABILITY_RED_PCT - 1] : [C.PROBABILITY_RED_PCT, 100];
  return Math.round(Math.max(low, Math.min(high, p)) * 10) / 10;
}

// 物體在畫面上的水平位置換算成 -1（最左）~ 1（最右），給左右聲道提示
export function horizontalPan(item, frameWidth) {
  const cx = (item.box[0] + item.box[2]) / 2;
  return Math.max(-1, Math.min(1, cx / Math.max(frameWidth, 1) * 2 - 1));
}

// 例如「正前方，頭上有障礙」。距離不念，交給警示音的節奏。
export function staticAlertText(hazard) {
  const template = C.STATIC_ALERT_TEXT[hazard.kind] || "{dir}，有{label}";
  return fmt(template, { dir: C.DIRECTION_TEXT[hazard.horizontalPosition], label: hazard.label });
}

function staticLogText(hazard) {
  return Number.isFinite(hazard.distanceM) ? `${hazard.label}（約 ${hazard.distanceM.toFixed(1)} 公尺）` : hazard.label;
}

const CALM_CLASSES = new Set(["car", "bus", "truck", "motorcycle", "bicycle"]);
const maxBy = (items, key) => items.reduce((a, b) => (key(b) > key(a) ? b : a));
const minBy = (items, key) => items.reduce((a, b) => (key(b) < key(a) ? b : a));

// 五種警報：
//   ① 即將撞上（TTC）：「不危險 → 危險」時念「危險」，TTC 降到 TTC_URGENT_SEC 內再念一次「停」。
//   ② 過近 / 速度過快：只算預測軌跡會進入行走路徑的物體（從旁邊經過的不報，這是報告的核心），
//      變紅時播報，持續紅色時提醒間隔由 ALARM_VOICE_REPEAT_SEC 逐次加倍到 ALARM_VOICE_REPEAT_MAX_SEC；
//      警示音一直響到物體離開紅色、語音念完後再過 ALARM_RELEASE_HOLD_SEC 才停。
//      同一個近物持續 ALARM_SETTLED_SEC 都沒有更靠近（排隊、跟人說話、站在牆前）就停掉警示音；
//      又靠近、出現新物體或即將撞上時立刻恢復。
//   ③ 靜態障礙（頭部高度障礙、柱子）：規則同 ②。
//   ④ 光線不足　⑤ 幀率過低
// 聲音只有一種（倒車雷達），語音一次也只念最緊急的一句；危險結束時念一次「警報解除」。
export class AlertEngine {
  static KINDS = ["proximity", "speed", "static"];

  constructor(minSafeFps = C.MIN_SAFE_FPS) {
    this.minSafeFps = minSafeFps;     // 0 代表不檢查幀率
    const each = v => Object.fromEntries(AlertEngine.KINDS.map(k => [k, v]));
    this.alarmLastSeen = each(-Infinity);
    this.lastAlarmVoice = each(-Infinity);
    this.alarmPan = each(0);
    this.alarmLevel = each("far");
    this.alarmSince = each(null);     // 這次警報（或上次又靠近）的時間
    this.alarmSeen = Object.fromEntries(AlertEngine.KINDS.map(k => [k, new Set()]));  // 這次警報看過的物體
    this.nearSince = new Map();       // 追蹤編號 → [第一次「過近」的時間, 最後看到的時間]（跟隨時只提醒一次用）
    this.alarmClosest = each(Infinity);
    this.alarmRepeats = each(0);
    this.staticSides = new Set();     // 這次障礙物警報已經念過的方向
    this.lastAlarmOn = -Infinity;
    this.ttcLastHit = new Map();      // 追蹤編號 → 最後一次判定即將撞上的時間
    this.ttcLastUrgent = new Map();
    this.ttcLastWarn = new Map();
    this.lastTtcSeen = -Infinity;
    this.lastTtcVoice = -Infinity;
    this.lastAnyVoice = -Infinity;
    this.lastSaid = new Map();        // 句子 → 上次念的時間
    this.heldBeep = null;             // 目前的警示音節奏 {level, pan, at}
    this.lastHazard = -Infinity;      // 最後一次真的看到危險的時間
    this.lastAlarmSpeech = -Infinity;
    this.lastSpeechUrgent = false;
    this.hazardSince = -Infinity;     // 這一段危險從什麼時候開始
    this.alarmSpoken = false;         // 這次危險念過警報，結束時才需要念「警報解除」
    this.darkSince = null;
    this.lastLowLightVoice = -Infinity;
    this.lastBlockedVoice = -Infinity;
    this.blockedSince = null;
    this.blockedGap = C.CAMERA_BLOCKED_REPEAT_SEC;
    this.stoppedSince = null;         // 使用者從什麼時候停下來
    this.vehicleBoxes = new Map();    // 車輛最近的框大小 → [[時間, 寬, 高]]
    this.calm = new Set();            // 已經改成輕響的車
    this.frameTimes = [];
    this.longGaps = 0;
    this.started = null;
    this.lastLowFpsVoice = -Infinity;
    this.lowFpsSince = null;
  }

  // 記下這次警報的進展：出現新物體或又靠近了，就回到最警覺的狀態
  noteAlarm(kind, items, ts) {
    const keys = items.map(item => item.trackId ?? `${item.label}|${item.horizontalPosition}`);
    const closest = Math.min(...items.map(item => item.distanceM));
    const changed = keys.some(k => !this.alarmSeen[kind].has(k))
      || closest < this.alarmClosest[kind] - C.ALARM_PROGRESS_M;
    keys.forEach(k => this.alarmSeen[kind].add(k));
    this.alarmClosest[kind] = Math.min(this.alarmClosest[kind], closest);
    if (changed || this.alarmSince[kind] == null) {
      this.alarmSince[kind] = ts;
      this.alarmRepeats[kind] = 0;
    }
  }

  endAlarm(kind) {
    this.alarmSince[kind] = null;
    this.alarmSeen[kind] = new Set();
    this.alarmClosest[kind] = Infinity;
    this.alarmRepeats[kind] = 0;
    if (kind === "static") this.staticSides = new Set();
  }

  // 近物一直待在原處：使用者多半是停著，或正在跟對方說話。距離不明時不能判斷，繼續警示
  settled(kind, ts) {
    return kind !== "speed" && this.alarmSince[kind] != null
      && ts - this.alarmSince[kind] >= C.ALARM_SETTLED_SEC
      && Number.isFinite(this.alarmClosest[kind]);
  }

  // 跟在別人後面走：人很近，但距離一直沒變。提醒過就不再響（「即將撞上」不受影響）
  followedLong(tr, ts) {
    // 框被切到時量不到「有沒有靠近」，會沿用舊的「距離沒變」。所以再看距離：1 秒內近了兩成以上，就是停下來或切進來了，要響
    const past = this.nearSince.get(tr.trackId)?.[2];
    if (past?.length && tr.distanceM < C.FOLLOW_CLOSING_RATIO * Math.max(...past.map(p => p[1]))) return false;
    return !!tr.hybrid?.steady && ts - (this.nearSince.get(tr.trackId)?.[0] ?? ts) >= C.ALARM_STEADY_SEC;
  }

  // 近 LOW_FPS_HOLD_SEC 秒的實際處理幀率
  frameRate(ts) {
    this.frameTimes.push(ts);
    while (ts - this.frameTimes[0] > C.LOW_FPS_HOLD_SEC) this.frameTimes.shift();
    const span = ts - this.frameTimes[0];
    if (span > 0) {
      this.longGaps = 0;
      return (this.frameTimes.length - 1) / span;
    }
    // 窗內只剩這一幀，代表上一幀已經是很久以前：一次多半是暫停，不算慢；連續兩次、或本來就已經在慢，才是真的慢
    if (ts !== this.started) this.longGaps++;
    return this.longGaps >= 2 || this.lowFpsSince != null ? 0 : Infinity;
  }

  // 一模一樣的句子剛念過：一串人陸續經過時，同一句話連續念只會讓人不想聽
  saidRecently(text, ts) {
    return ts - (this.lastSaid.get(text) ?? -Infinity) < C.SAME_TEXT_GAP_SEC;
  }

  // 分三級：注意（TTC_DANGER_SEC 內）→ 危險（TTC_WARN_SEC 內）→ 停（TTC_URGENT_SEC 內）。
  // 判定短暫閃斷（TTC_RELEASE_SEC 內）不算重新靠近，否則同一個人會被一直喊
  ttcSpeech(ttcHits, ts, out, close) {      // close：就在身邊的東西
    // 記憶裡的是「念過」的物體：還在危險就延長；沒念過的（被語音間隔擋下）下一幀還要再試，不能吃掉
    const fresh = (hits, memory) => {
      for (const [id, t] of memory) if (ts - t > C.TTC_RELEASE_SEC) memory.delete(id);
      for (const tr of hits) if (memory.has(tr.trackId)) memory.set(tr.trackId, ts);
      return hits.filter(tr => !memory.has(tr.trackId));
    };
    const say = (template, tr) => fmt(template, { dir: C.DIRECTION_TEXT[tr.horizontalPosition], obj: tr.label });
    // 由急到緩；[門檻秒數, 念過的名單, 完整句, 升級時的短句, 優先順序]
    const tiers = [
      [C.TTC_URGENT_SEC, this.ttcLastUrgent, C.TTC_URGENT_ALERT_TEXT, C.TTC_URGENT_SHORT_TEXT, C.SPEECH_PRIORITY.urgent],
      [C.TTC_WARN_SEC, this.ttcLastWarn, C.TTC_ALERT_TEXT, C.TTC_ALERT_SHORT_TEXT, C.SPEECH_PRIORITY.ttc],
      [C.TTC_DANGER_SEC, this.ttcLastHit, C.TTC_NOTICE_TEXT, C.TTC_NOTICE_TEXT, C.SPEECH_PRIORITY.notice],
    ];
    const news = tiers.map(([sec, memory]) => fresh(ttcHits.filter(tr => tr.ttcSec <= sec), memory));
    for (let i = 0; i < tiers.length; i++) {
      const [, , full, short, priority] = tiers[i];
      // 已經念過方向的同一個物體升級時只念一個詞（「危險」「停」）：三級在一兩秒內接連發生，整句會互相打斷
      const text = tr => (this.ttcLastHit.has(tr.trackId) && i < 2 ? short : say(full, tr));
      let candidates = news[i];
      // 剛念過的同一句先不念（沒念到的留在名單裡，之後還在危險會再試）；警示音照響，「停」與升級不受限
      if (i > 0) candidates = candidates.filter(tr => this.ttcLastHit.has(tr.trackId) && i < 2 || !this.saidRecently(text(tr), ts));
      // 同一句「停，右前方機車」一秒內剛開口（一排機車、追蹤換編號）：再念一次只會把自己打斷，當成已經念過。警示音照響；方向或東西不同照樣馬上念
      if (i === 0) candidates = candidates.filter(tr => {
        if (text(tr) !== say(full, tr) || ts - (this.lastSaid.get(text(tr)) ?? -Infinity) >= C.STOP_SAME_GAP_SEC) return true;
        for (const [, memory] of tiers) memory.set(tr.trackId, ts);
        return false;
      });
      if (i === 2 && ts - this.lastTtcVoice < C.ALARM_VOICE_MIN_GAP_SEC) candidates = [];
      // 「注意，某方向某物」才剛開口就被「危險」打斷，兩句都聽不清楚：讓它先念完；「停」不等
      if (i === 1 && ts - this.lastTtcVoice < C.TTC_ESCALATE_MIN_GAP_SEC) candidates = [];
      if (!candidates.length) continue;
      const worst = minBy(candidates, tr => tr.ttcSec);
      let line = text(worst);
      // 另一側也有人快撞上：分兩句的話，第二句要排隊晚一秒多（「危險」還會被「停」蓋掉），先聽到「左前方」的人會往右躲，所以合成一句
      const opposite = { left: "right", right: "left" }[worst.horizontalPosition];
      const other = i < 2 && opposite && line === say(full, worst)
        && (ttcHits.find(tr => tr.horizontalPosition === opposite && tr.ttcSec <= C.TTC_WARN_SEC)
          // 另一側的人就在身邊，雖然沒有要撞上，往那邊躲一樣會撞到（147 號 5.3 秒：左邊喊停，右邊 1.2 公尺也有人）
          ?? close.find(tr => tr.horizontalPosition === opposite));
      if (other) {
        line = fmt(full, { dir: C.BOTH_SIDES_TEXT, obj: other.label === worst.label ? worst.label : C.BOTH_SIDES_MIXED });
        for (const tr of [worst, other]) this.lastSaid.set(say(full, tr), ts);
        for (let j = i; j < tiers.length; j++) tiers[j][1].set(other.trackId, ts);   // 已經一起喊過「停」，另一個人跟著變急時不再多念一聲「停」
      }
      for (let j = i; j < tiers.length; j++) tiers[j][1].set(worst.trackId, ts);   // 比這一級緩的都算念過
      this.lastTtcVoice = ts;
      out.alerts.push([`${worst.label}即將撞上`, worst.horizontalPosition]);
      out.speech.push([line, priority]);
      return;
    }
  }

  // 使用者停著、車子在畫面裡也沒有變大：回傳這些車，只用輕響提醒。walking 不是 false（在走、不知道）時照原本的規則
  calmVehicles(tracks, ts, walking) {
    if (walking === false) this.stoppedSince ??= ts; else { this.stoppedSince = null; this.calm.clear(); }
    const mid = v => [...v].sort((a, b) => a - b)[v.length >> 1], W = C.CALM_WINDOW_SEC, quiet = [];
    for (const tr of tracks) {
      if (!CALM_CLASSES.has(tr.rawLabel)) continue;
      const rows = this.vehicleBoxes.get(tr.trackId) ?? [];
      rows.push([ts, tr.box[2] - tr.box[0], tr.box[3] - tr.box[1]]);
      while (ts - rows[0][0] > W) rows.shift();
      this.vehicleBoxes.set(tr.trackId, rows);
      const early = rows.filter(q => q[0] < rows[0][0] + W / 4), late = rows.filter(q => q[0] > ts - W / 4);
      const still = this.stoppedSince != null && ts - this.stoppedSince >= C.CALM_STOP_SEC && ts - rows[0][0] >= 0.75 * W
        && [1, 2].every(i => mid(late.map(q => q[i])) < C.CALM_GROW * mid(early.map(q => q[i])));
      const alarming = tr.proximityLevel === "RED" && tr.onCourse !== false || tr.inCollisionZone && tr.ttcSec <= C.TTC_DANGER_SEC;
      if (still && (alarming || this.calm.has(tr.trackId))) { this.calm.add(tr.trackId); quiet.push(tr); } else this.calm.delete(tr.trackId);
    }
    for (const [id, rows] of this.vehicleBoxes) if (ts - rows[rows.length - 1][0] > W) { this.vehicleBoxes.delete(id); this.calm.delete(id); }
    return quiet;
  }

  // ts 單位為秒；walking：使用者在走 true、停著 false、不知道 null
  update(allTracks, ts, speaking, { brightness = null, blank = false, frameWidth = C.FRAME_WIDTH, staticHazards = [], walking = null } = {}) {
    // 這一幀沒有真的看到的物體（暫留）不能發出警報：可能只是鏡頭轉走了
    const seenNow = allTracks.filter(tr => !tr.isPredicted), quiet = this.calmVehicles(seenNow, ts, walking);
    const tracks = quiet.length ? seenNow.filter(tr => !quiet.includes(tr)) : seenNow;
    const out = { alerts: [], speech: [], alarmOn: {}, bannerOn: {}, beep: null, beepPan: 0,
                  lowLight: false, cameraBlocked: false, lowFps: false, fps: 0 };

    // ① 即將撞上
    const ttcHits = tracks.filter(tr => Number.isFinite(tr.ttcSec) && tr.ttcSec <= C.TTC_DANGER_SEC
                                        && tr.inCollisionZone);
    if (ttcHits.length) this.lastTtcSeen = ts;
    // 以預測軌跡為主：軌跡不會進入行走路徑的物體，再近、再快也不發警報（沒有這個欄位時視為在路徑上）
    // 剛冒出來的物體先不報「很近／很快」：人多時常有一兩幀把兩個人框成一個大框，一出現就是「過近」
    // 慢的手機（約每秒 3 格）一格就隔了這麼久，等下一格人已經走過面前：行人和車看到就報（153 支影片每秒 3 格重播，這種 16 次都是真的）；障礙物會框錯，照舊要等
    const slowPhone = this.fps * C.ALARM_MIN_TRACK_AGE_SEC <= 1;
    // 框成一個大框時，框裡一定有剛才還在追的人；框裡沒有別人就是真的有人冒出來，不等（152 號 86 秒：有人從 0.9 公尺前切過，只看到一格，以前沒響）
    // 裡面的人要有大框一半高才可能是合併：1 公尺的人擋住 8 公尺外的人，不是合併
    const coversOther = tr => !tr.box || allTracks.some(o => o !== tr && o.box && (o.box[0] + o.box[2]) / 2 > tr.box[0] && (o.box[0] + o.box[2]) / 2 < tr.box[2]
      && (o.box[1] + o.box[3]) / 2 > tr.box[1] && (o.box[1] + o.box[3]) / 2 < tr.box[3] && (o.box[3] - o.box[1]) * 2 >= tr.box[3] - tr.box[1]);
    const onCourse = tracks.filter(tr => (tr.onCourse !== false || !C.TRAJECTORY_FIRST)
      && ((tr.ageSec ?? Infinity) >= C.ALARM_MIN_TRACK_AGE_SEC || !C.OBSTACLE_CLASSES.includes(tr.rawLabel) && (slowPhone || !coversOther(tr))));
    this.ttcSpeech(ttcHits, ts, out, onCourse.filter(tr => tr.proximityLevel === "RED"));

    // ② 過近 / 速度過快、③ 靜態障礙
    const trackLog = template => tr => fmt(template(tr), { obj: tr.label });
    const trackSay = template => tr => `${C.DIRECTION_TEXT[tr.horizontalPosition]}，${fmt(template(tr), { obj: tr.label })}`;
    const proximityText = () => C.PROXIMITY_ALERT_TEXT;
    const speedText = tr => (tr.speedSource === "lateral" ? C.LATERAL_ALERT_TEXT : C.SPEED_ALERT_TEXT);
    const levelIndex = l => BEEP_LEVELS.indexOf(l);
    // 橫越：遠處的車不會撞到人，距離不明時寧可提醒。
    // 朝使用者靠近的「很快」不另外報：那就是「注意／危險／停」，再多一種說法只會搶話（人多時也最容易亂報）
    const speedMatters = tr => tr.speedSource === "lateral"
      && (!Number.isFinite(tr.distanceM) || tr.distanceM <= C.SPEED_ALERT_MAX_M);
    for (const tr of tracks) {
      const seen = this.nearSince.get(tr.trackId);
      if (seen) seen[1] = ts; else if (tr.proximityLevel === "RED") this.nearSince.set(tr.trackId, [ts, ts, []]);
      const near = this.nearSince.get(tr.trackId);
      if (near && Number.isFinite(tr.distanceM)) near[2] = [...near[2].filter(p => ts - p[0] <= 1), [ts, tr.distanceM]];
    }
    for (const [id, seen] of this.nearSince) if (ts - seen[1] > C.CLEAR_AFTER_SEC) this.nearSince.delete(id);
    for (const tr of tracks) if (this.followedLong(tr, ts)) { tr.followed = true; tr.collisionProbability = riskFromLevel(tr); }   // 畫面和聲音同一個判斷
    const alarmSources = {
      // 已經判定「過近」的物體，距離不明時至少用「近」的節奏
      // 最近的最危險；只看佔畫面比例的話，遠處的公車會蓋過被切到一半的近人
      proximity: [onCourse.filter(tr => tr.proximityLevel === "RED" && !tr.followed),
                  tr => (Number.isFinite(tr.distanceM) ? -tr.distanceM : -1e6) + tr.occupancyRatio * 1e-3,
                  trackLog(proximityText), trackSay(proximityText),
                  tr => BEEP_LEVELS[Math.max(levelIndex(beepLevel(tr.distanceM)), levelIndex("near"))]],
      speed: [onCourse.filter(tr => tr.speedLevel === "fast" && speedMatters(tr)), tr => tr.speedPctS,
              trackLog(speedText), trackSay(speedText), tr => beepLevel(tr.distanceM)],
      static: [[...staticHazards], h => -h.distanceM, staticLogText, staticAlertText, h => beepLevel(h.distanceM)],
    };
    const waiting = [];               // 這一幀想念的句子，最後只念最緊急的一句
    const present = {};               // 這一幀真的還看得到的警報（alarmOn 會多留一下，只用來決定要不要重念）
    const hitIds = new Set(ttcHits.filter(tr => this.ttcLastHit.has(tr.trackId)).map(tr => tr.trackId));
    // 畫面上的警報字條（bannerOn）：和警示音一起停。以前多亮 1.5 秒，框已經全綠、聲音也停了還寫「即將撞上」。
    // alarmOn 不變：語音念完前不解除、「警報解除」要不要念都靠它
    const releaseHold = allTracks.some(tr => tr.onCourse !== false) ? C.BEEP_DOWN_HOLD_SEC : C.BEEP_OFF_HOLD_SEC;
    for (const [kind, [redItems, severity, logText, sayText, level]] of Object.entries(alarmSources)) {
      const wasOn = ts - this.alarmLastSeen[kind] <= C.ALARM_RELEASE_HOLD_SEC;
      // 語音播放時警示音會暫停；念完前不算解除，否則短暫的紅色狀態只聽得到一聲
      if (redItems.length || (wasOn && speaking)) this.alarmLastSeen[kind] = ts;
      present[kind] = redItems.length > 0;
      if (redItems.length) {
        const worst = maxBy(redItems, severity);
        this.alarmPan[kind] = horizontalPan(worst, frameWidth);
        this.alarmLevel[kind] = level(worst);
        this.noteAlarm(kind, redItems, ts);
        const sinceVoice = ts - this.lastAlarmVoice[kind];
        const repeatGap = Math.min(C.ALARM_VOICE_REPEAT_SEC * 2 ** Math.max(0, this.alarmRepeats[kind] - 1),
                                   C.ALARM_VOICE_REPEAT_MAX_SEC);
        // 已經在喊「危險／停」的物體不用再說一次「很近／很快」，警示音會持續響
        // 念完「右前方」，左邊又冒出一個障礙物：人可能正往左閃，這一側第一次出現也要念
        const newSide = kind === "static" && worst.horizontalPosition !== "center" && this.staticSides.size > 0 && !this.staticSides.has(worst.horizontalPosition);
        const unannounced = redItems.filter(item => !hitIds.has(item.trackId));
        if (unannounced.length && sinceVoice >= C.ALARM_VOICE_MIN_GAP_SEC
            && (!wasOn || newSide || (sinceVoice >= repeatGap && this.alarmRepeats[kind] < C.ALARM_VOICE_MAX_SAYS))) {
          const speak = maxBy(unannounced, severity);
          if (!this.saidRecently(sayText(speak), ts)) waiting.push({ priority: C.SPEECH_PRIORITY[kind], kind, text: sayText(speak), log: logText(speak),
                         dir: speak.horizontalPosition });
        }
      }
      out.alarmOn[kind] = ts - this.alarmLastSeen[kind] <= C.ALARM_RELEASE_HOLD_SEC;
      if (!out.alarmOn[kind]) this.endAlarm(kind);
      out.bannerOn[kind] = ts - this.alarmLastSeen[kind] <= releaseHold;
    }
    out.alarmOn.ttc = ts - this.lastTtcSeen <= C.ALARM_RELEASE_HOLD_SEC;
    out.bannerOn.ttc = ts - this.lastTtcSeen <= releaseHold;
    if (Object.values(out.alarmOn).some(Boolean) || quiet.length || seenNow.some(tr => tr.proximityLevel === "RED")) this.lastAlarmOn = ts;   // 車或人還在旁邊：不能說「警報解除」

    // 唯一的警示音：在所有響著的警報中挑最急的節奏（同節奏時依語音優先順序）
    // 警示音只跟著「現在還看得到的危險」：東西不在了就停，不等警報解除
    if (ttcHits.length || AlertEngine.KINDS.some(k => present[k])) {
      if (ts - this.lastHazard > C.CLEAR_AFTER_SEC) this.hazardSince = ts;
      this.lastHazard = ts;
    }
    // 路徑上還看得到東西時，判定只是暫時閃斷（對方還在走過來）：多等一下，不能把「危險」念到一半切掉
    const inView = allTracks.some(tr => tr.onCourse !== false);   // 含漏抓一兩幀、暫留中的物體
    const offHold = inView ? C.BEEP_DOWN_HOLD_SEC : C.BEEP_OFF_HOLD_SEC;
    // 「停」不切：人近到畫面裝不下時偵測會斷，那正是最需要聽完的時候
    out.hush = speaking && !this.lastSpeechUrgent && ts - this.lastAlarmSpeech < 5
      && ts - this.lastHazard >= (inView ? C.ALARM_RELEASE_HOLD_SEC : C.BEEP_OFF_HOLD_SEC);
    const candidates = AlertEngine.KINDS.filter(k => present[k] && !this.settled(k, ts))
      .map(k => [this.alarmLevel[k], C.SPEECH_PRIORITY[k], this.alarmPan[k]]);
    if (ttcHits.length) {
      const nearest = minBy(ttcHits, tr => tr.ttcSec);
      candidates.push([nearest.ttcSec <= C.TTC_URGENT_SEC ? "close" : nearest.ttcSec <= C.TTC_WARN_SEC ? "near" : "far", C.SPEECH_PRIORITY.ttc,
                       horizontalPan(nearest, frameWidth)]);
    }
    // 變急馬上變；要變緩得先穩定 BEEP_DOWN_HOLD_SEC，危險消失則 BEEP_OFF_HOLD_SEC 後就停。判定在邊緣閃爍時節奏才不會快慢快慢亂跳
    const best = candidates.length ? maxBy(candidates, c => levelIndex(c[0]) * 100 + c[1]) : null;
    const held = this.heldBeep;
    if (best && (!held || levelIndex(best[0]) >= levelIndex(held.level))) {
      this.heldBeep = { level: best[0], pan: best[2], at: ts };
    } else if (held && ts - held.at >= (best ? C.BEEP_DOWN_HOLD_SEC : offHold)) {
      this.heldBeep = best ? { level: best[0], pan: best[2], at: ts } : null;
    } else if (held && best) {
      held.pan = best[2];
    }
    if (this.heldBeep) {
      out.beep = beepPattern(this.heldBeep.level);
      out.beepPan = this.heldBeep.pan;
    } else if (this.calm.size) {        // 有別的危險在響時不輕響；漏抓一兩幀也不中斷
      out.beep = C.CALM_BEEP;
      if (quiet.length) this.calmPan = horizontalPan(quiet[0], frameWidth);
      out.beepPan = this.calmPan ?? 0;
    }

    // 一次只念最緊急的一句；剛念過警報就先等一下，沒念到的下一幀還有機會，不會被吃掉
    if (out.speech.length) {
      this.lastAnyVoice = ts;
    } else if (waiting.length && ts - this.lastAnyVoice >= C.ALARM_VOICE_GLOBAL_GAP_SEC) {
      const pick = maxBy(waiting, item => item.priority);
      this.lastAlarmVoice[pick.kind] = this.lastAnyVoice = ts;
      this.alarmRepeats[pick.kind]++;
      if (pick.kind === "static") this.staticSides.add(pick.dir);
      out.alerts.push([pick.log, pick.dir]);
      out.speech.push([pick.text, pick.priority]);
    }

    for (const [text] of out.speech) this.lastSaid.set(text, ts);
    if (out.speech.length) {
      this.lastAlarmSpeech = ts;
      this.lastSpeechUrgent = out.speech.some(s => s[1] >= C.SPEECH_PRIORITY.urgent);
    }
    // 危險結束：只有真的念過警報才說解除
    if (out.speech.length) {
      this.alarmSpoken = true;
    } else if (this.alarmSpoken && !speaking && ts - this.lastAlarmOn >= C.CLEAR_AFTER_SEC) {
      this.alarmSpoken = false;
      if (this.lastHazard - this.hazardSince >= C.CLEAR_MIN_ALARM_SEC) out.speech.push([C.CLEAR_TEXT, C.SPEECH_PRIORITY.info]);
    }

    // ④ 光線不足、鏡頭被擋住。blank：畫面沒有內容（手指透光、衣服、過曝），不一定暗，但偵測器這時完全沒在辨識
    const blocked = blank || brightness != null && brightness < C.CAMERA_BLOCKED_MEAN;
    this.blockedSince = blocked ? this.blockedSince ?? ts : null;
    if (blocked || brightness != null && brightness < C.LOW_LIGHT_MEAN) {
      if (this.darkSince == null) this.darkSince = ts;
      out.lowLight = ts - this.darkSince >= C.LOW_LIGHT_HOLD_SEC;
      out.cameraBlocked = blocked && ts - this.blockedSince >= C.LOW_LIGHT_HOLD_SEC;
      if (out.cameraBlocked) {
        if (ts - this.lastBlockedVoice >= this.blockedGap) {
          if (Number.isFinite(this.lastBlockedVoice)) this.blockedGap = Math.min(this.blockedGap * 2, 300);
          this.lastBlockedVoice = ts;
          out.alerts.push([C.CAMERA_BLOCKED_TEXT, null]);
          out.speech.push([C.CAMERA_BLOCKED_TEXT, C.SPEECH_PRIORITY.info]);
        }
      } else if (out.lowLight && ts - this.lastLowLightVoice >= C.LOW_LIGHT_REPEAT_SEC) {
        this.lastLowLightVoice = ts;
        out.alerts.push([C.LOW_LIGHT_TEXT, null]);
        out.speech.push([C.LOW_LIGHT_TEXT, C.SPEECH_PRIORITY.info]);
      }
    } else {
      this.darkSince = null;
      if (ts - this.lastBlockedVoice >= C.CAMERA_BLOCKED_REPEAT_SEC) this.blockedGap = C.CAMERA_BLOCKED_REPEAT_SEC;
    }

    // ⑤ 幀率過低：啟動滿 LOW_FPS_HOLD_SEC 秒後才判斷
    if (this.started == null) this.started = ts;
    out.fps = this.fps = this.frameRate(ts);
    out.lowFps = ts - this.started >= C.LOW_FPS_HOLD_SEC && out.fps < this.minSafeFps;
    if (!out.lowFps) this.lowFpsSince = null;
    else if (this.lowFpsSince == null) this.lowFpsSince = ts;
    if (out.lowFps && ts - this.lowFpsSince >= C.LOW_FPS_VOICE_AFTER_SEC
        && ts - this.lastLowFpsVoice >= C.LOW_FPS_REPEAT_SEC) {
      this.lastLowFpsVoice = ts;
      out.alerts.push([C.LOW_FPS_TEXT, null]);
      out.speech.push([C.LOW_FPS_TEXT, C.SPEECH_PRIORITY.info]);
    }
    return out;
  }
}

// 語音用的距離：單眼估計本來就不精準，念到整數公尺就好
export function spokenDistance(distanceM) {
  if (!Number.isFinite(distanceM)) return "";
  return distanceM < 1 ? "不到 1 公尺" : `約 ${Math.round(distanceM)} 公尺`;
}

// 物體的公尺數什麼時候可以念：框高和深度一致；沒有深度可比時（慢的手機會關掉），整個人都看得到才念（和地磚比過，誤差約 2%）。
// 只看得到上半身時只知道不會比畫面下緣的地面遠，念「2 公尺內」。
// 汽車、機車整台看得到才念（程式/vehicle_dist.py：中位差約 5%，但汽車 27 台有 9 台差兩成以上，所以只念整數公尺）；貨車、公車沒有驗證過，不念
function spokenTrackDistance(tr) {
  if (tr.distanceAgrees) return spokenDistance(tr.distanceM);
  if (tr.occluded || Number.isFinite(tr.depthM)) return "";
  if (tr.rawLabel === "car" || tr.rawLabel === "motorcycle") return tr.truncated?.length ? "" : spokenDistance(tr.distanceM);
  if (tr.rawLabel !== "person") return "";
  const cut = tr.truncated ?? [], feet = !cut.includes("bottom");
  if (feet) return cut.includes("top") ? "" : spokenDistance(tr.distanceM);
  return tr.distanceM < 2.5 ? (tr.distanceM < 1 ? "不到 1 公尺" : "2 公尺內") : "";
}
// 怎麼動：量得到速度就和畫面上寫的同一個判斷，量不到才看框有沒有變大
function spokenMotion(tr) {
  if (hitSec(tr) != null) return "可能撞上";
  if (!Number.isFinite(tr.speedMs)) return tr.approachState === "approaching" ? "正在靠近" : "";
  return tr.speedMs < C.GROUND_MIN_SPEED_M_S ? "" : { near: "正在靠近", cross: "正在橫越", away: "正在遠離" }[tr.heading] ?? "";
}

const LEVEL_RANK = { STOP: 3, DANGER: 2, NOTICE: 1, SAFE: 0 };

// 使用者主動詢問「目前狀況」時念的一句話：靜態障礙優先，其餘依警示等級（跟語音同一套）、再依距離排序。

export function sceneSummary(tracks, staticHazards = [], limit = C.SCENE_MAX_ITEMS) {
  // 暫留的（剛漏看一兩格）也要念：不然前面明明有人卻回答「沒有偵測到物體」
  // 一模一樣的（同方向、同名稱、同距離、同動作）合成「左前方 2 個行人」：不重複念，也不會把別的東西擠掉
  const groups = new Map();
  const add = (item, ...rest) => {
    const dir = C.DIRECTION_TEXT[item.horizontalPosition], tail = rest.filter(Boolean).map(x => `，${x}`).join(""), key = dir + item.label + tail;
    const g = groups.get(key) ?? { n: 0, text: () => (g.n > 1 ? `${dir} ${g.n} 個${item.label}${tail}` : key) };
    g.n++; groups.set(key, g);
  };
  for (const h of [...staticHazards].sort((a, b) => a.distanceM - b.distanceM)) add(h, spokenDistance(h.distanceM));
  const ranked = [...tracks].sort((a, b) => (LEVEL_RANK[alertLevelOf(b)] - LEVEL_RANK[alertLevelOf(a)]) || (a.distanceM - b.distanceM));
  for (const tr of ranked) add(tr, spokenTrackDistance(tr), spokenMotion(tr));
  if (!groups.size) return C.SCENE_EMPTY_TEXT;
  const all = [...groups.values()], left = all.slice(limit).reduce((n, g) => n + g.n, 0);
  return `偵測到 ${staticHazards.length + tracks.length} 個物體。${all.slice(0, limit).map(g => g.text()).join("；")}。${left ? `另外還有 ${left} 個。` : ""}`;
}

// 面板要顯示的摘要：最快物體、最高碰撞風險、最近的行人
export function frameSummary(allTracks) {
  const tracks = allTracks.filter(tr => !tr.isPredicted);      // 暫留的物體畫面上沒有框，儀表也不能寫
  if (!tracks.length) return { fastest: null, highest: null, nearest: null };
  // 「最快的物體」只算會自己動的；椅子等障礙物變快是使用者在走
  const movers = tracks.filter(tr => !C.OBSTACLE_CLASSES.includes(tr.rawLabel));
  const fastest = movers.length ? maxBy(movers, tr => tr.speedMs ?? -1) : null;
  const highest = maxBy(tracks, tr => LEVEL_RANK[alertLevelOf(tr)] * 1000 + tr.collisionProbability);
  return {
    fastest: fastest && { label: fastest.label, ms: fastest.speedMs ?? null, lateral: fastest.heading === "cross", receding: fastest.heading === "away" },
    highest: { label: highest.label, probability: highest.collisionProbability,
               ttc: hitSec(highest),
               reason: riskReasonText(highest) },
    nearest: nearestInfo(tracks),
  };
}
