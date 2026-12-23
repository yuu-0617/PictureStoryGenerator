// えほんのたね — 起動・スプラッシュ・はじめての準備・ホーム・暗証番号・設定
import {
  $, $$, api, ApiError, store, show, onShow, sleep, play, unlockAudio, filler, helpVoice, keepHelpVoices, forgetOldChild, calledName, CALLS, hashPin, isBedtime,
  currentScreen
} from "./core.js";
import {startPictureTalk} from "./talk.js";
import {openShelf} from "./tales.js";

export const session = {guardian: null, settings: null, usage: null, beta: null};

function mountTane(slot) {
  if (!slot || slot.querySelector(".tane")) return slot?.querySelector(".tane");
  slot.append($("#tane-template").content.cloneNode(true));
  return slot.querySelector(".tane");
}
export {mountTane};

function status(el, message, error = false) {
  el.textContent = message || "";
  el.classList.toggle("error", Boolean(error));
}

// 保存できたことを、押したボタンそのもので知らせる
const savedTimers = new Map();
function resetSaved(button) {
  clearTimeout(savedTimers.get(button));
  savedTimers.delete(button);
  button.textContent = "保存する";
  button.classList.remove("saved");
}
function showSaved(button) {
  resetSaved(button);
  button.textContent = "✓ 保存しました";
  button.classList.add("saved");
  savedTimers.set(button, setTimeout(() => resetSaved(button), 2500));
}

// 規約・プライバシーポリシー・使い方を、アプリの上に重ねて開く
const DOC_LINK = 'a[href="/static/terms.html"], a[href="/static/privacy.html"], a[href="/static/beta-guide.html"]';
document.addEventListener("click", (event) => {
  const link = event.target.closest?.(DOC_LINK);
  const sheet = $("#doc-sheet");
  if (!link || !sheet.showModal) return; // 古い端末では、これまでどおり別のページで開く
  event.preventDefault();
  $("#doc-title").textContent = link.textContent;
  $("#doc-frame").src = link.getAttribute("href");
  sheet.showModal();
});
$("#doc-frame").addEventListener("load", () => {
  const page = $("#doc-frame").contentDocument;
  page?.querySelector(".back")?.remove(); // 枠の中でアプリが開き直されないように
  const heading = page?.querySelector("h1")?.textContent;
  if (heading) $("#doc-title").textContent = heading;
});
$("#doc-close").addEventListener("click", () => $("#doc-sheet").close());

// ---------- この子のこと（入力欄） ----------
function renderChildForm(root) {
  const c = store.data.child;
  root.dataset.uid ||= Math.random().toString(36).slice(2); // 2つの入力欄で年齢の選択が混ざらないように
  root.innerHTML = `
    <label>呼び名<input data-f="name" type="text" maxlength="16" placeholder="例：はる（本名でなくても構いません）"></label>
    <label>呼び方</label>
    <fieldset class="age-chips call-chips" aria-label="呼び方">
      ${CALLS.map((v) => `<label><input type="radio" name="call-${root.dataset.uid}" value="${v}"><span>${v || "付けない"}</span></label>`).join("")}
      <p class="note" data-call-preview></p>
    </fieldset>
    <label>年齢</label>
    <fieldset class="age-chips" aria-label="年齢">
      ${[["", "答えない"], ["2", "2歳"], ["3", "3歳"], ["4", "4歳"], ["5", "5歳"], ["6", "6歳"], ["7", "7歳以上"]]
        .map(([v, t]) => `<label><input type="radio" name="age-${root.dataset.uid}" value="${v}"><span>${t}</span></label>`).join("")}
    </fieldset>
    <label>好きなもの <small>（任意）</small><input data-f="likes" type="text" maxlength="60" placeholder="例：電車、恐竜"></label>
    <label>お話に出してほしくないもの <small>（任意）</small><input data-f="avoid" type="text" maxlength="60" placeholder="例：おばけ、暗い場所"></label>`;
  $("[data-f=name]", root).value = c.name || "";
  $(`.call-chips input[value="${c.call ?? "さん"}"]`, root).checked = true;
  const preview = () => {
    const {name, call} = readChildForm(root);
    $("[data-call-preview]", root).textContent = name ? `「${calledName({name, call})}」と呼びます。` : "";
  };
  $("[data-f=name]", root).oninput = preview;
  $$(".call-chips input", root).forEach((el) => { el.onchange = preview; });
  $("[data-f=likes]", root).value = c.likes || "";
  $("[data-f=avoid]", root).value = c.avoid || "";
  const age = $(`input[name^="age-"][value="${c.age ?? ""}"]`, root);
  if (age) age.checked = true;
  preview();
}

function readChildForm(root) {
  const age = $('input[name^="age-"]:checked', root)?.value;
  return {
    name: $("[data-f=name]", root).value.trim(),
    call: $(".call-chips input:checked", root)?.value ?? "さん",
    age: age ? Number(age) : null,
    likes: $("[data-f=likes]", root).value.trim(),
    avoid: $("[data-f=avoid]", root).value.trim()
  };
}

// ---------- 声えらび ----------
const VOICES = [
  {id: "Puck", name: "男の人の声", note: "明るく、はきはき"},
  {id: "Achernar", name: "女の人の声", note: "やわらかく、ゆっくり"}
];

function renderVoicePick(root) {
  root.innerHTML = VOICES.map((v) => `
    <div class="voice-card" role="button" tabindex="0" data-voice="${v.id}" aria-pressed="false">
      <span><b>${v.name}<em class="picked">✓ 選択中</em></b><small>${v.note}</small></span>
      <button class="listen" data-listen="${v.id}" aria-label="${v.name}を聞く">▶</button>
    </div>`).join("");
  const refresh = () => $$(".voice-card", root).forEach((card) =>
    card.setAttribute("aria-pressed", String(card.dataset.voice === store.data.voice)));
  refresh();
  root.onclick = (event) => {
    unlockAudio();
    const card = event.target.closest(".voice-card");
    if (!card) return;
    store.save({voice: card.dataset.voice});
    $$("[data-voice-pick]").forEach((other) => other !== root && renderVoicePick(other));
    refresh();
    play(`/static/voice/${card.dataset.voice}/sample.wav`); // 選んだら、その声で話す
  };
}

// ---------- 暗証番号の入力パッド ----------
function pinPad(padEl, dotsEl, onComplete) {
  let digits = "";
  const keys = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "", "0", "⌫"];
  padEl.innerHTML = keys.map((k) => k ? `<button data-k="${k}" aria-label="${k === "⌫" ? "1つ消す" : k}">${k}</button>` : `<button class="blank" tabindex="-1"></button>`).join("");
  const paint = () => $$("i", dotsEl).forEach((dot, i) => dot.classList.toggle("on", i < digits.length));
  padEl.onclick = async (event) => {
    const key = event.target.closest("[data-k]")?.dataset.k;
    if (!key) return;
    if (key === "⌫") digits = digits.slice(0, -1);
    else if (digits.length < 4) digits += key;
    paint();
    if (digits.length === 4) {
      const value = digits;
      await sleep(120);
      digits = "";
      paint();
      onComplete(value);
    }
  };
  paint();
  return {shake() { dotsEl.classList.remove("shake"); void dotsEl.offsetWidth; dotsEl.classList.add("shake"); }};
}

async function setPin(pin) {
  const salt = crypto.getRandomValues(new Uint32Array(2)).join("-");
  store.save({pinSalt: salt, pinHash: await hashPin(pin, salt)});
}

// ---------- 起動 ----------
async function loadSession() {
  try {
    session.beta = await api("/api/v1/beta/status");
  } catch {
    session.beta = {enrollment_open: true, invite_required: true, terms_version: ""};
  }
  try {
    const me = await api("/api/v1/auth/me");
    Object.assign(session, {guardian: me.guardian, settings: me.settings, usage: me.usage});
    return true;
  } catch {
    return false;
  }
}

export async function refreshUsage() {
  try { session.usage = await api("/api/v1/usage/today"); } catch { /* 次に開いたときに */ }
  paintSeeds();
}

async function splash() {
  const el = $(".splash");
  // ?splash を付けて開くと、いつでも初回と同じ長さで見られる（見た目の確認用）
  const quick = store.data.splashSeen && !new URLSearchParams(location.search).has("splash");
  el.classList.toggle("quick", quick);
  show("splash");
  const ready = loadSession();
  await sleep(quick ? 1000 : 2000); // 初回は、まばたきが終わるまで
  await ready; // 通信が遅いときは、アイコンを出したまま待つ
  store.save({splashSeen: true});
  el.classList.add("leaving");
  await sleep(380); // "leaving" は付けたまま（外すと一瞬もとの濃さに戻ってちらつく）
  return ready;
}

async function boot() {
  store.load();
  registerServiceWorker();
  const loggedIn = await splash();
  if (!loggedIn || !store.data.setupDone || !store.data.pinHash) {
    startSetup(loggedIn);
  } else {
    goHome();
  }
}

// ---------- はじめての準備 ----------
const STEPS = ["welcome", "account", "consent", "child", "voice", "pin", "done"];
let stepIndex = 0;

function goStep(name) {
  stepIndex = STEPS.indexOf(name);
  $$(".setup .step").forEach((el) => { el.hidden = el.dataset.step !== name; });
  $(".setup-progress span").style.width = `${(stepIndex / (STEPS.length - 1)) * 100}%`;
  $(".setup").scrollTop = 0;
  if (name === "child") renderChildForm($(".setup [data-child-form]"));
  if (name === "voice") renderVoicePick($(".setup [data-voice-pick]"));
  if (name === "pin") startPinSetup();
  if (name === "done") mountTane($(".done-art .tane-slot"));
}

function nextStep() {
  let next = STEPS[stepIndex + 1];
  if (next === "account" && session.guardian) next = "consent";
  if (next === "consent" && store.data.consentId) next = "child";
  goStep(next);
}

function startSetup(loggedIn) {
  show("setup");
  goStep(loggedIn ? (store.data.consentId ? "child" : "consent") : "welcome");
}

let registerMode = true;
function paintAccountMode() {
  $("#account-title").textContent = registerMode ? "アカウント登録" : "ログイン";
  $("#acc-submit").textContent = registerMode ? "登録する" : "ログインする";
  $("#acc-toggle").textContent = registerMode ? "登録済みの方はログイン" : "初めての方は新規登録";
  $("#acc-invite-wrap").hidden = !registerMode || !session.beta?.invite_required;
  $("#acc-terms-wrap").hidden = !registerMode;
  $("#acc-password").autocomplete = registerMode ? "new-password" : "current-password";
}

async function submitAccount() {
  const email = $("#acc-email").value.trim();
  const password = $("#acc-password").value;
  const out = $("#acc-status");
  if (!email || password.length < 10) return status(out, "メールアドレスと、10文字以上のパスワードを入れてください", true);
  const json = {email, password};
  if (registerMode) {
    if (session.beta?.invite_required && !$("#acc-invite").value.trim()) return status(out, "招待コードを入れてください", true);
    if (!$("#acc-terms").checked) return status(out, "利用規約とプライバシーポリシーへの同意にチェックしてください", true);
    Object.assign(json, {invite_code: $("#acc-invite").value.trim(), terms_accepted: true, terms_version: session.beta?.terms_version});
  }
  $("#acc-submit").disabled = true;
  status(out, registerMode ? "登録しています…" : "ログインしています…");
  try {
    const data = await api(registerMode ? "/api/v1/auth/register" : "/api/v1/auth/login", {method: "POST", json});
    Object.assign(session, {guardian: data.guardian, settings: data.settings, usage: data.usage});
    if (!session.settings) await loadSession();
    status(out, "");
    nextStep();
  } catch (error) {
    status(out, error.message, true);
  } finally {
    $("#acc-submit").disabled = false;
  }
}

export async function giveConsent() {
  const data = await api("/api/v1/consents", {
    method: "POST",
    json: {
      guardian_confirmed: true,
      policy_version: session.beta?.terms_version || "beta",
      purposes: ["画像と回答を使ったAI絵本生成", "完成した絵本の保存", "サービス品質と安全性の維持"]
    }
  });
  store.save({consentId: data.consent_id});
  return data.consent_id;
}

async function submitConsent() {
  const out = $("#consent-status");
  if (!$("#consent-check").checked) return status(out, "内容をご確認のうえ、チェックを入れてください", true);
  try {
    await giveConsent();
    // 「すべて削除」のあとの同意しなおし。声と暗証番号は決めてあるので、すぐ使える
    if (store.data.setupDone && store.data.pinHash) return goHome();
    nextStep();
  } catch (error) {
    status(out, error.message, true);
  }
}

function startPinSetup() {
  let first = "";
  $("#pin-setup-title").textContent = "暗証番号の設定";
  status($("#pin-setup-status"), "");
  const pad = pinPad($("#pin-setup-pad"), $("#pin-setup-dots"), async (pin) => {
    if (!first) {
      first = pin;
      $("#pin-setup-title").textContent = "確認のため、もう一度入力してください";
      return;
    }
    if (pin !== first) {
      first = "";
      pad.shake();
      $("#pin-setup-title").textContent = "暗証番号の設定";
      return status($("#pin-setup-status"), "番号が一致しませんでした。最初から入力してください", true);
    }
    await setPin(pin);
    if (pinChangeReturn) {
      pinChangeReturn = false;
      openParent("rules");
      status($("#rules-status"), "暗証番号を変えました");
    } else {
      nextStep();
    }
  });
}

// ---------- ホーム（子ども） ----------
function paintSeeds() {
  const u = session.usage;
  const box = $("#seeds");
  if (!u || !box) return;
  // 寝る前は、昼とは別の1冊だけを見せる
  const night = isBedtime(session.settings);
  const limit = (night ? u.night_book_limit : u.daily_book_limit) || (night ? 1 : 3);
  const left = (night ? u.night_books_remaining : u.books_remaining) ?? limit;
  box.innerHTML = Array.from({length: Math.min(limit, 10)}, (_, i) =>
    `<i class="${i < limit - left ? "used" : ""}"></i>`).join("");
  box.setAttribute("aria-label", `きょう あと ${left}かい`);
}

export function goHome() {
  const night = isBedtime(session.settings);
  $(".home").classList.toggle("night", night);
  const tane = mountTane($("#home-tane"));
  tane.dataset.state = "idle";
  const called = calledName(store.data.child);
  $("#home-bubble").textContent = `${called ? `${called}、` : ""}${night ? "ねる まえの おはなし しよう" : "なにして あそぶ？"}`;
  show("home");
  keepHelpVoices();
  refreshUsage();
}

// きょうの冊数か画面の時間を使い切ったか（写真をとったあとで断らないよう、先に見る）
export function usedUp() {
  const u = session.usage;
  if (u && isBedtime(session.settings)) return u.night_books_remaining <= 0; // 寝る前は、昼とは別に1冊
  return Boolean(u) && (u.books_remaining <= 0 || u.screen_seconds_remaining <= 0);
}

export function showEnough(message) {
  // 文字が読めなくても分かるように。message があるのは、おうちの人を呼んでほしいとき
  // 寝る前は行き止まりにせず、何回でも聞ける昔話へ
  const night = !message && isBedtime(session.settings);
  play(message ? helpVoice("yobu") : filler(night ? "yoru" : "oshimai"));
  mountTane($("#enough-tane")).dataset.state = "sleep";
  $("#enough-msg").innerHTML = message || (night
    ? "おえかきの おはなしは、また あした。<br>むかしばなしを きこうか"
    : "きょうは ここまで。<br>また あした あそぼうね");
  $("#enough-shelf").hidden = !night;
  $(".sleep").classList.toggle("night", night); // 寝る前に、急に明るくしない
  show("enough");
}

// ---------- 暗証番号で設定を開く ----------
let pinChangeReturn = false;

function openPinGate() {
  show("pin");
  status($("#pin-status"), "");
  $("#pin-reset").hidden = true;
  const pad = pinPad($("#pin-pad"), $("#pin-dots"), async (pin) => {
    if (await hashPin(pin, store.data.pinSalt) === store.data.pinHash) {
      openParent();
    } else {
      pad.shake();
      status($("#pin-status"), "暗証番号が違います", true);
    }
  });
}

async function resetPinWithPassword() {
  const password = $("#pin-reset-password").value;
  if (!session.guardian?.email || !password) return;
  try {
    await api("/api/v1/auth/login", {method: "POST", json: {email: session.guardian.email, password}});
    $("#pin-reset-password").value = "";
    pinChangeReturn = true;
    show("setup");
    goStep("pin");
  } catch {
    status($("#pin-status"), "パスワードが違います", true);
  }
}

// ---------- 設定（保護者） ----------
function selectTab(name) {
  $$(".tabs [data-tab]").forEach((tab) => tab.setAttribute("aria-selected", String(tab.dataset.tab === name)));
  $$(".settings .tab").forEach((panel) => { panel.hidden = panel.dataset.panel !== name; });
}

function openParent(tab = store.data.consentId ? "child" : "account") {
  renderChildForm($(".settings [data-child-form]"));
  renderVoicePick($(".settings [data-voice-pick]"));
  $("#today-note").value = store.data.todayNote || "";
  const s = session.settings || {};
  $("#rule-books").value = s.daily_book_limit ?? 3;
  $("#rule-screen").value = s.daily_screen_minutes ?? 20;
  $("#rule-bedtime").value = s.bedtime_start || "20:00";
  const mode = $(`input[name=mode][value="${store.data.mode}"]`);
  if (mode) mode.checked = true;
  $("#acc-current").textContent = session.guardian?.email || "";
  paintUsage();
  ["#child-save", "#rules-save"].forEach((id) => resetSaved($(id)));
  ["#child-status", "#rules-status", "#account-status"].forEach((id) => status($(id), ""));
  $("#consent-again").hidden = Boolean(store.data.consentId);
  selectTab(tab);
  show("parent");
}

function paintUsage() {
  const u = session.usage || {};
  $("#usage-now").innerHTML = `
    <div>昼に作った紙芝居<b>${u.books_created ?? 0} / ${u.daily_book_limit ?? "-"}冊</b>寝る前：${u.night_books_created ?? 0} / ${u.night_book_limit ?? 1}冊</div>
    <div>今日の利用時間<b>${Math.round((u.screen_seconds ?? 0) / 60)} / ${u.daily_screen_minutes ?? "-"}分</b></div>`;
}

async function saveRules() {
  const button = $("#rules-save");
  button.disabled = true;
  status($("#rules-status"), "");
  try {
    session.settings = await api("/api/v1/settings", {
      method: "PUT",
      json: {
        daily_book_limit: Number($("#rule-books").value),
        daily_screen_minutes: Number($("#rule-screen").value),
        bedtime_start: $("#rule-bedtime").value,
        timezone: session.settings?.timezone || "Asia/Tokyo"
      }
    });
    store.save({mode: $("input[name=mode]:checked")?.value || "auto"});
    await refreshUsage();
    paintUsage(); // 上の「今日の冊数・時間」にも、すぐ出す
    showSaved(button);
  } catch (error) {
    resetSaved(button);
    status($("#rules-status"), error.message, true);
  } finally {
    button.disabled = false;
  }
}

async function deleteData() {
  if (!store.data.consentId) return status($("#account-status"), "削除するデータはありません");
  if (!confirm("写真・紙芝居・声と、この端末の「お子さんのこと」をすべて削除します。元に戻すことはできません。")) return;
  try {
    await api(`/api/v1/consents/${encodeURIComponent(store.data.consentId)}`, {method: "DELETE"});
    store.save({consentId: "", child: {name: "", age: null, likes: "", avoid: ""}, todayNote: ""});
    forgetOldChild();
    openParent("account");
    status($("#account-status"), "削除しました。また使うときは、もう一度同意をお願いします");
  } catch (error) {
    status($("#account-status"), error.message, true);
  }
}

async function deleteAccount() {
  const password = prompt("確認のため、パスワードを入れてください");
  if (!password) return;
  if (!confirm("アカウントと、写真・紙芝居・声、この端末の「お子さんのこと」をすべて削除します。元に戻すことはできません。")) return;
  try {
    await api("/api/v1/auth/account", {method: "DELETE", json: {password}});
    store.reset();
    location.reload();
  } catch (error) {
    status($("#account-status"), error.message, true);
  }
}

async function logout() {
  await reportScreen(true);
  try { await api("/api/v1/auth/logout", {method: "POST"}); } catch { /* そのまま */ }
  Object.assign(session, {guardian: null, settings: null, usage: null});
  store.save({setupDone: false, consentId: ""});
  location.reload();
}

// 同意が取り消されていたとき（403）。保護者に頼む画面へ
export async function needConsentAgain() {
  store.save({consentId: ""});
  showEnough("おうちの人を よんでね。<br><small>（設定で、もう一度 同意が ひつようです）</small>");
}

// ---------- 画面を見た時間 ----------
// 子どもの画面が出ているあいだだけ数え、1分ごとにサーバーへ送る（1日の上限に使う）。
const KID_SCREENS = new Set(["home", "confirm-pic", "talk", "kami", "shelf", "enough"]);
let screenMs = 0, lastTick = performance.now(), reporting = false;
setInterval(() => {
  const now = performance.now();
  if (KID_SCREENS.has(currentScreen) && document.visibilityState === "visible") screenMs += now - lastTick;
  lastTick = now;
  if (screenMs >= 60000) reportScreen();
  followClock();
}, 5000);

// ホームを開いたまま寝る時刻や朝になったら、画面も合わせる
function followClock() {
  if (currentScreen === "home" && $(".home").classList.contains("night") !== isBedtime(session.settings)) goHome();
}

export async function reportScreen(force = false) {
  const seconds = Math.min(600, Math.floor(screenMs / 1000));
  if (!session.guardian || reporting || seconds <= 0 || (!force && seconds < 60)) return;
  reporting = true;
  try {
    session.usage = await api("/api/v1/usage/screen", {method: "POST", json: {seconds}});
    screenMs -= seconds * 1000;
  } catch { /* 次の機会に */ } finally {
    reporting = false;
  }
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") reportScreen(true);
  else if (session.guardian) refreshUsage(); // 開いたまま日が変わったとき、きのうの残りで断らない
  followClock();
});

function registerServiceWorker() {
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("/static/sw.js").catch(() => {});
}

// ---------- ボタン ----------
$$(".setup [data-next]").forEach((b) => b.addEventListener("click", () => { unlockAudio(); nextStep(); }));
$("#acc-toggle").addEventListener("click", () => { registerMode = !registerMode; paintAccountMode(); });
$("#acc-submit").addEventListener("click", submitAccount);
$("#consent-submit").addEventListener("click", submitConsent);
$(".setup [data-step=child] [data-next]").addEventListener("click", () => {
  store.save({child: readChildForm($(".setup [data-child-form]"))});
}, true);
$("#setup-finish").addEventListener("click", () => { unlockAudio(); store.save({setupDone: true}); goHome(); });
onShow("setup", paintAccountMode);

$("#open-parent").addEventListener("click", openPinGate);
$("#pin-cancel").addEventListener("click", goHome);
$("#pin-forgot").addEventListener("click", () => { $("#pin-reset").hidden = false; });
$("#pin-reset-go").addEventListener("click", resetPinWithPassword);
$$(".tabs [data-tab]").forEach((tab) => tab.addEventListener("click", () => selectTab(tab.dataset.tab)));
$("#parent-close").addEventListener("click", () => { unlockAudio(); goHome(); });
$("#child-save").addEventListener("click", () => {
  store.save({child: readChildForm($(".settings [data-child-form]")), todayNote: $("#today-note").value.trim()});
  showSaved($("#child-save"));
});
$("#rules-save").addEventListener("click", saveRules);
$("#pin-change").addEventListener("click", () => { pinChangeReturn = true; show("setup"); goStep("pin"); });
$("#logout").addEventListener("click", logout);
$("#consent-again").addEventListener("click", () => {
  $("#consent-check").checked = false;
  status($("#consent-status"), "");
  show("setup");
  goStep("consent");
});
$("#delete-data").addEventListener("click", deleteData);
$("#delete-account").addEventListener("click", deleteAccount);
$("#enough-back").addEventListener("click", goHome);
$("#enough-shelf").addEventListener("click", () => { unlockAudio(); openShelf(); });

$("#pick-picture").addEventListener("click", (event) => {
  unlockAudio();
  if (store.data.consentId && !usedUp()) return;
  event.preventDefault(); // 写真を選ぶ画面を開かない
  if (!store.data.consentId) return needConsentAgain();
  showEnough();
});
$("#picture-input").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) startPictureTalk(file);
});
$("#open-shelf").addEventListener("click", () => { unlockAudio(); openShelf(); });

export {status};
boot();
