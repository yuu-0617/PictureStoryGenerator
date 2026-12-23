// えほんのたね — 画面どうしで使う道具（API、端末に保存する設定、声の再生、画面の切り替え）

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// ---------- サーバー ----------
export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

export async function api(url, {method = "GET", json, form} = {}) {
  const options = {method, headers: {}};
  if (json !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(json);
  } else if (form) {
    options.body = form;
  }
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? "入力を確かめてください" : data.detail;
    throw new ApiError(detail || `うまくいきませんでした（${response.status}）`, response.status);
  }
  return data;
}

// ---------- 端末に保存するもの（サーバーには送らない） ----------
// この子のこと・暗証番号・声・同意の番号など。保護者の端末にだけ置く。
const STORE_KEY = "ehon.app.v1";
const OLD_CHILD_KEY = "ehon.child.v1";

const defaults = () => ({
  setupDone: false,
  splashSeen: false,
  pinHash: "",
  pinSalt: "",
  voice: "Puck",
  mode: "auto", // auto（時刻で決める）/ day / bedtime
  consentId: "",
  child: {name: "", age: null, likes: "", avoid: ""},
  todayNote: ""
});

export const store = {
  data: defaults(),
  load() {
    try {
      this.data = {...defaults(), ...JSON.parse(localStorage.getItem(STORE_KEY) || "{}")};
      const old = JSON.parse(localStorage.getItem(OLD_CHILD_KEY) || "null");
      if (old && !this.data.child.name && !this.data.child.age) {
        this.data.child = {...this.data.child, ...old, name: old.name || ""};
      }
    } catch {
      this.data = defaults();
    }
    return this.data;
  },
  save(patch = {}) {
    this.data = {...this.data, ...patch};
    localStorage.setItem(STORE_KEY, JSON.stringify(this.data));
    return this.data;
  },
  reset() {
    localStorage.removeItem(STORE_KEY);
    localStorage.removeItem(OLD_CHILD_KEY);
    this.data = defaults();
  }
};

// 「すべて削除」のとき、旧版の置き場所に残った分も消す
export const forgetOldChild = () => localStorage.removeItem(OLD_CHILD_KEY);

// 呼び捨てにしない。保護者が選んだ「ちゃん・くん・さん」を付ける（選ぶ前は「さん」、"" は付けない）
export const CALLS = ["ちゃん", "くん", "さん", ""];
export function calledName({name = "", call = "さん"} = {}) {
  const base = name.trim();
  return !base || /(ちゃん|くん|さん|さま|君|様)$/.test(base) ? base : base + call;
}
export const childName = () => calledName(store.data.child) || "きみ";

export async function hashPin(pin, salt) {
  const bytes = new TextEncoder().encode(`${salt}:${pin}`);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// ---------- 声 ----------
// iPhone は「指で触ったとき」に一度鳴らした audio でないと、あとから鳴らせない。
// すべての声を1つの audio で鳴らし、子どもがボタンを押すたびに unlockAudio() を呼ぶ。
const player = new Audio();
player.preload = "auto";
player.setAttribute("playsinline", "");
let unlocked = false;

export function unlockAudio() {
  if (unlocked) return;
  player.src = "/static/voice/silence.wav";
  player.play().then(() => { unlocked = true; }).catch(() => {});
}

// 一時停止。止めているあいだは、次の声も絵も進まない（紙芝居・寝る前のお話だけで使う）
const hold = {on: false, allowed: false, waiting: null, go: [], changed: null};
const start = () => player.play().catch(() => { if (!hold.on) hold.waiting?.(); });
export const isPaused = () => hold.on;
export const unpaused = () => (hold.on ? new Promise((resolve) => hold.go.push(resolve)) : Promise.resolve());

export function setPaused(on) {
  if (on === hold.on || (on && !hold.allowed)) return;
  hold.on = on;
  if (on) player.pause();
  else {
    if (hold.waiting) start(); // 止めた所から続ける
    hold.go.splice(0).forEach((resolve) => resolve());
  }
  hold.changed?.(on);
}

// 一時停止を使える場面かどうか。使えない場面へ移るときは、止めたままにしない
export function allowPause(allowed, changed = null) {
  if (!allowed) setPaused(false);
  hold.allowed = allowed;
  hold.changed = allowed ? changed : null;
}

// 電話やロック画面の操作で声が止まった・動いたときも、ボタンの見た目を合わせる
player.addEventListener("pause", () => {
  const finished = player.ended || player.duration - player.currentTime < 0.3; // 声の終わりを、止められたと取りちがえない
  if (hold.waiting && player.paused && !finished) setPaused(true);
});
player.addEventListener("play", () => { if (hold.waiting && !player.paused) setPaused(false); });

let playToken = 0;
export function play(url) {
  const token = ++playToken;
  player.onended?.(); // 前の声を待っている所を、待たせたままにしない
  return new Promise((resolve) => {
    if (!url) return resolve();
    const done = () => {
      if (token === playToken) {
        player.onended = player.onerror = null;
        hold.waiting = null;
      }
      resolve();
    };
    player.onended = done;
    player.onerror = done;
    hold.waiting = done;
    player.src = url;
    if (!hold.on) start();
  });
}

export function stopVoice() {
  playToken += 1;
  hold.waiting = null;
  player.onended?.();
  player.pause();
}

// 前もって作った短い声（あいづち等）。声は保護者が選んだもの。
export const filler = (key) => `/static/voice/${store.data.voice}/${key}.wav`;
// 困ったときの声は、通信が切れていても鳴るように、先に端末へ読み込んでおく
const kept = {};
export function keepHelpVoices() {
  for (const url of [filler("mou-ikkai"), filler("yobu")]) {
    if (kept[url]) continue;
    kept[url] = url;
    fetch(url).then((r) => (r.ok ? r.blob() : Promise.reject()))
      .then((blob) => { kept[url] = URL.createObjectURL(blob); })
      .catch(() => { delete kept[url]; });
  }
}
export const helpVoice = (key) => kept[filler(key)] || filler(key);
export const HYOSHIGI = "/static/voice/hyoshigi.wav";

export async function synthesize(text) {
  const data = await api("/api/v1/tts/synthesize", {
    method: "POST",
    json: {text, role: "character", voice: store.data.voice}
  });
  return `${data.audio_url}?t=${Date.now()}`;
}

// ---------- 画面の切り替え ----------
const listeners = {};
export let currentScreen = "";

// 画面の深さ。深い方へ進むときは右から滑ってきて、戻るときは左から（アプリの画面遷移と同じ）
const DEPTH = {splash: 0, setup: 1, home: 1, enough: 1, "confirm-pic": 2, shelf: 2, pin: 2,
  talk: 3, kami: 3, rest: 3, parent: 3};

export function show(name) {
  const from = currentScreen;
  const leaving = from && from !== name ? $(`.screen[data-screen="${from}"]`) : null;
  $$(".screen").forEach((el) => {
    const on = el.dataset.screen === name;
    if (el !== leaving) el.hidden = !on;
    el.setAttribute("aria-hidden", on ? "false" : "true");
  });
  const entering = $(`.screen[data-screen="${name}"]`);
  if (leaving && entering) {
    const kind = from === "splash" ? "fade" : (DEPTH[name] ?? 1) >= (DEPTH[from] ?? 1) ? "push" : "pop";
    entering.classList.remove("enter-push", "enter-pop", "enter-fade");
    leaving.classList.remove("leave-push", "leave-pop", "leave-fade");
    void entering.offsetWidth;
    entering.classList.add(`enter-${kind}`);
    leaving.classList.add(`leave-${kind}`);
    setTimeout(() => {
      leaving.classList.remove(`leave-${kind}`);
      if (currentScreen !== leaving.dataset.screen) leaving.hidden = true;
      entering.classList.remove(`enter-${kind}`);
    }, 340);
  }
  currentScreen = name;
  (listeners[name] || []).forEach((fn) => fn());
  document.dispatchEvent(new CustomEvent("screen", {detail: name}));
}

export function onShow(name, fn) {
  (listeners[name] ||= []).push(fn);
}

// ---------- 昼 / 寝る前 ----------
export function isBedtime(settings) {
  if (store.data.mode === "day") return false;
  if (store.data.mode === "bedtime") return true;
  if (!settings?.bedtime_start) return false;
  const [h, m] = settings.bedtime_start.split(":").map(Number);
  const parts = new Intl.DateTimeFormat("en-GB", {
    timeZone: settings.timezone || "Asia/Tokyo", hour: "2-digit", minute: "2-digit", hour12: false
  }).formatToParts(new Date());
  const hour = Number(parts.find((p) => p.type === "hour").value) % 24;
  const minute = Number(parts.find((p) => p.type === "minute").value);
  const now = hour * 60 + minute;
  return now >= h * 60 + m || now < 6 * 60;
}

// ---------- 押しているあいだだけ聞く ----------
// iPhone は、マイクが開いているあいだ「通話中」の扱いになり、音量が通話用に変わる。
// だから、エコー消し（通話用の処理）は使わず、押しているあいだだけ開く。声は録音中に流さないので、エコーは出ない。
let micStream = null;
let micOpening = null; // 許可を待つあいだに押し直されても、2つ開かない
let pressCount = 0;

// iPhone に、いまの音の使い方を伝える（対応していないブラウザでは何もしない）
function audioMode(type) {
  try { if (navigator.audioSession) navigator.audioSession.type = type; } catch { /* 伝えられなくても録音はできる */ }
}

export async function microphone() {
  if (micStream?.active) return micStream;
  micOpening ||= (async () => {
    audioMode("play-and-record");
    try {
      micStream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: false}});
      return micStream;
    } catch (error) {
      audioMode("playback");
      throw error;
    } finally {
      micOpening = null;
    }
  })();
  return micOpening;
}

export function releaseMicrophone() {
  if (!micStream) return;
  micStream.getTracks().forEach((track) => track.stop());
  micStream = null;
  audioMode("playback"); // ふつうの音量に戻す。マイクを止めたあとでないと戻らない
}

// 子どもが初めてボタンを押した瞬間に許可の画面が出ると、指が離れて録音できない。
// 保護者がそばにいる「はい」のときに先に聞いておく（使えなくても、そのまま進む）。
let micAsked = false;
export async function askMicrophoneOnce() {
  if (micAsked) return;
  try {
    await microphone();
    micAsked = true;
  } catch { /* 文字で入れられるので、ここでは止めない */ } finally {
    releaseMicrophone(); // 開いたままだと、iPhone の音が小さくなるため
  }
}

// 写真を長い辺 1600px までの JPEG にする。iPhone の 2400万画素の写真は、
// そのままだとサーバーの上限（2000万画素）で断られる。送る時間も短くなる。
const PHOTO_MAX_EDGE = 1600;
export async function shrinkPhoto(file) {
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const scale = PHOTO_MAX_EDGE / Math.max(img.naturalWidth, img.naturalHeight);
    if (!(scale < 1)) return file;
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(img.naturalWidth * scale);
    canvas.height = Math.round(img.naturalHeight * scale);
    const context = canvas.getContext("2d");
    context.fillStyle = "#fff"; // 透明な所が黒くならないように
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(img, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.88));
    return blob ? new File([blob], "picture.jpg", {type: "image/jpeg"}) : file;
  } catch {
    return file; // 縮められない形式は、これまでどおり元のまま送る
  } finally {
    URL.revokeObjectURL(url);
  }
}

// button を押しているあいだ録音し、離したら Blob を返す。
// hooks.onPress / onRelease で見た目を変える。cancel() で中止（null を返す）。
export function holdToRecord(button, hooks = {}) {
  let rec = null, chunks = [], pressedAt = 0, finished = false, resolveFn;
  const promise = new Promise((resolve) => { resolveFn = resolve; });
  const finish = (value) => {
    if (finished) return;
    finished = true;
    button.classList.remove("on", "pressed");
    button.onpointerdown = button.onpointerup = button.onpointercancel = null;
    resolveFn(value);
  };
  button.classList.add("on");
  button.oncontextmenu = (event) => event.preventDefault();
  button.onpointerdown = async (event) => {
    event.preventDefault();
    if (finished || rec?.state === "recording") return;
    unlockAudio();
    button.setPointerCapture?.(event.pointerId);
    button.classList.add("pressed");
    stopVoice();
    hooks.onPress?.();
    pressedAt = performance.now();
    const mine = ++pressCount;
    try {
      const stream = await microphone();
      if (mine !== pressCount) return; // 押し直された。新しいほうが録音する
      if (!button.classList.contains("pressed")) { releaseMicrophone(); hooks.onRelease?.(); return; }
      chunks = [];
      rec = new MediaRecorder(stream);
      rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
      rec.onstop = () => {
        releaseMicrophone(); // 返事の声を流す前に閉じる
        hooks.onRelease?.();
        if (performance.now() - pressedAt < 600) {
          hooks.onTooShort?.();
          return;
        }
        finish({blob: new Blob(chunks, {type: rec.mimeType || "audio/webm"})});
      };
      rec.start();
    } catch {
      releaseMicrophone();
      button.classList.remove("pressed");
      hooks.onRelease?.();
      finish({micError: true});
    }
  };
  const release = () => {
    if (!button.classList.contains("pressed")) return;
    button.classList.remove("pressed");
    if (rec?.state === "recording") rec.stop();
    else hooks.onRelease?.();
  };
  button.onpointerup = release;
  button.onpointercancel = release;
  return {
    promise,
    cancel(value = null) {
      if (rec?.state === "recording") { rec.onstop = null; rec.stop(); }
      releaseMicrophone();
      button.classList.remove("pressed");
      hooks.onRelease?.();
      finish(value);
    },
    give(text) { finish({text}); }
  };
}

export async function transcribe(blob) {
  try {
    const form = new FormData();
    form.append("file", blob, "child-reply.webm");
    const data = await api("/api/v1/transcribe", {method: "POST", form});
    return (data.text || "").trim();
  } catch {
    return "";
  }
}
